// Copyright 2026 肖其顿 (XIAO QI DUN)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package gfxgo

import (
	"context"
	"encoding/binary"
	"math"
	"sync"
)

// 滤镜临时缓冲上限、跨平台安全边距上限与单趟盒式模糊最大窗口宽度常量
const (
	filterScratchMaxBytes = 36 << 20
	filterMaxMargin       = math.MaxInt32 / 8
	blurMaxBoxWidth       = 1 << 23
)

// filterScratchPool与filterInvAlphaLUT复用滤镜临时工作缓冲并缓存256级Alpha倒数表
var (
	filterScratchPool = sync.Pool{
		New: func() any {
			return new(filterScratch)
		},
	}
	filterInvAlphaLUT [256]float64
)

// BlurFilter 实现基于三趟可分离盒式高斯近似的二维图层模糊滤镜，Radius单位为像素（px）
type BlurFilter struct {
	Radius float64
}

// DropShadowFilter 实现带平移、模糊与可选纯阴影输出的图层投影滤镜，DX、DY与Radius单位均为像素（px），Color为非预乘RGBA颜色
type DropShadowFilter struct {
	DX         float64
	DY         float64
	Radius     float64
	Color      Color
	ShadowOnly bool
}

// InnerShadowFilter 实现裁剪在源形状Alpha内部的内阴影图层滤镜，DX、DY与Radius单位均为像素（px），Color为非预乘RGBA颜色
type InnerShadowFilter struct {
	DX     float64
	DY     float64
	Radius float64
	Color  Color
}

// GlowFilter 实现基于源Alpha外扩模糊与可选纯光晕输出的外发光滤镜，Radius单位为像素（px），Color为非预乘RGBA颜色
type GlowFilter struct {
	Radius   float64
	Color    Color
	GlowOnly bool
}

// SoftEdgeFilter 实现基于精确欧氏距离场的Alpha边缘腐蚀羽化滤镜，Radius单位为像素（px）
type SoftEdgeFilter struct {
	Radius float64
}

// ColorMatrixFilter 实现工作于非预乘归一化[0,1]RGBA空间的5x4行主序色彩矩阵逐像素点滤镜，偏移列Matrix[4]/Matrix[9]/Matrix[14]/Matrix[19]为[0,1]归一化值（与SVG feColorMatrix一致），输出时重新预乘
type ColorMatrixFilter struct {
	Matrix [20]float64
}

// blurBoxPass 描述单趟一维盒式模糊的左右半宽
type blurBoxPass struct {
	left  int
	right int
}

// filterScratch 封装滤镜执行期间可复用的2块字节临时缓冲与行累加器、距离场工作切片
type filterScratch struct {
	buf0   []byte
	buf1   []byte
	acc    []uint32
	distSq []int32
	edtV   []int
	edtZ   []float64
	edtF   []float64
}

// init 预计算ColorMatrixFilter解预乘所需的256级Alpha倒数查找表
func init() {
	for i := 1; i < 256; i++ {
		filterInvAlphaLUT[i] = 1.0 / float64(i)
	}
}

// acquireFilterScratch 从全局池借出滤镜临时工作缓冲
// 返回: *filterScratch 临时工作缓冲
func acquireFilterScratch() *filterScratch {
	return filterScratchPool.Get().(*filterScratch)
}

// releaseFilterScratch 归还滤镜临时工作缓冲并释放超过预算上限的超大底层切片
// 入参: sc 临时工作缓冲
func releaseFilterScratch(sc *filterScratch) {
	total := int64(cap(sc.buf0)) + int64(cap(sc.buf1)) + int64(cap(sc.acc))*4 + int64(cap(sc.distSq))*4 + int64(cap(sc.edtV))*8 + int64(cap(sc.edtZ))*8 + int64(cap(sc.edtF))*8
	if total > filterScratchMaxBytes {
		*sc = filterScratch{}
	}
	filterScratchPool.Put(sc)
}

// ensureSlice 按需复用或扩容指定类型切片至目标长度
// 入参: dst 切片指针, n 目标长度
// 返回: []T 长度为n的切片
func ensureSlice[T any](dst *[]T, n int) []T {
	if cap(*dst) < n {
		*dst = make([]T, n)
	}
	return (*dst)[:n]
}

// filterContext 归一化可能为空的Context
// 入参: ctx 输入Context
// 返回: context.Context 非空Context
func filterContext(ctx context.Context) context.Context {
	if ctx == nil {
		return context.Background()
	}
	return ctx
}

// sanitizeFiniteFloat 将NaN与无穷大浮点值归零
// 入参: v 原始浮点值
// 返回: float64 有限浮点值
func sanitizeFiniteFloat(v float64) float64 {
	if v-v != 0 {
		return 0
	}
	return v
}

// clampUnit64 将float64安全裁剪至[0,1]区间并屏蔽NaN
// 入参: v 输入值
// 返回: float64 裁剪结果
func clampUnit64(v float64) float64 {
	if !(v > 0) {
		return 0
	}
	if v >= 1 {
		return 1
	}
	return v
}

// clampFilterMargin 将浮点边距安全向上取整并限制在跨平台非负整型上限内
// 入参: v 原始浮点边距
// 返回: int 安全的非负像素边距
func clampFilterMargin(v float64) int {
	if !(v > 0) || v-v != 0 {
		return 0
	}
	c := math.Ceil(v)
	if c >= float64(filterMaxMargin) {
		return filterMaxMargin
	}
	return int(c)
}

// blurBoxPasses 根据高斯标准差半径求解方差误差最小且严格零偏移的三趟盒式模糊参数与总支撑半宽
// 入参: radius 高斯模糊半径
// 返回: [3]blurBoxPass 三趟盒滤参数, int 总邻域支撑半宽
func blurBoxPasses(radius float64) ([3]blurBoxPass, int) {
	if !(radius > 0) || radius-radius != 0 {
		return [3]blurBoxPass{}, 0
	}
	maxRadius := float64(blurMaxBoxWidth/2 - 2)
	if radius > maxRadius {
		radius = maxRadius
	}
	targetVar := 12.0 * radius * radius
	if targetVar < 3.0 {
		return [3]blurBoxPass{}, 0
	}
	wIdeal := math.Sqrt(4.0*radius*radius + 1.0)
	ol := int(math.Floor(wIdeal))
	if ol&1 == 0 {
		ol--
	}
	ou := ol + 2
	bestErr := math.Inf(1)
	var best [3]blurBoxPass
	tryTriple := func(p0, p1, p2 blurBoxPass) {
		w0 := float64(p0.left + p0.right + 1)
		w1 := float64(p1.left + p1.right + 1)
		w2 := float64(p2.left + p2.right + 1)
		if w0 == 1 && w1 == 1 && w2 == 1 {
			return
		}
		v := (w0*w0 - 1) + (w1*w1 - 1) + (w2*w2 - 1)
		diff := math.Abs(v - targetVar)
		if diff < bestErr {
			bestErr = diff
			best = [3]blurBoxPass{p0, p1, p2}
		}
	}
	pl := blurBoxPass{left: ol / 2, right: ol / 2}
	pu := blurBoxPass{left: ou / 2, right: ou / 2}
	tryTriple(pl, pl, pl)
	tryTriple(pl, pl, pu)
	tryTriple(pl, pu, pu)
	tryTriple(pu, pu, pu)
	for _, ev := range [3]int{ol - 1, ol + 1, ol + 3} {
		if ev < 2 {
			continue
		}
		k := ev / 2
		pe0 := blurBoxPass{left: k, right: k - 1}
		pe1 := blurBoxPass{left: k - 1, right: k}
		o := ev - 1
		tryTriple(pe0, pe1, blurBoxPass{left: o / 2, right: o / 2})
		o = ev + 1
		tryTriple(pe0, pe1, blurBoxPass{left: o / 2, right: o / 2})
	}
	margin := best[0].left + best[1].left + best[2].left
	return best, margin
}

// buildTintPremulLUT 预计算非预乘颜色在0..255遮罩权重下的256级精确打包小端预乘RGBA8查找表
// 入参: c 非预乘颜色
// 返回: [256]uint32 打包预乘RGBA8查找表
func buildTintPremulLUT(c Color) [256]uint32 {
	var lut [256]uint32
	cr := float64(clampUnit32(c.R))
	cg := float64(clampUnit32(c.G))
	cb := float64(clampUnit32(c.B))
	ca := float64(clampUnit32(c.A))
	for i := 1; i < 256; i++ {
		a := ca * (float64(i) / 255.0)
		a8 := clampByte(a * 255.0)
		r8 := clampByte(cr * a * 255.0)
		g8 := clampByte(cg * a * 255.0)
		b8 := clampByte(cb * a * 255.0)
		lut[i] = uint32(r8) | uint32(g8)<<8 | uint32(b8)<<16 | uint32(a8)<<24
	}
	return lut
}

// copyRGBA8Rows 将预乘RGBA8像素按行跨度复制到目标切片
// 入参: dst 目标字节切片, dstStride 目标行跨度, src 源字节切片, srcStride 源行跨度, w 宽度, h 高度
func copyRGBA8Rows(dst []byte, dstStride int, src []byte, srcStride, w, h int) {
	rowBytes := w * 4
	if dstStride == rowBytes && srcStride == rowBytes {
		copy(dst[:rowBytes*h], src[:rowBytes*h])
		return
	}
	for y := range h {
		copy(dst[y*dstStride:y*dstStride+rowBytes], src[y*srcStride:y*srcStride+rowBytes])
	}
}

// unpackSurfaceRGBA8 将任意格式表面解码为紧凑预乘RGBA8字节缓冲并响应Context取消
// 入参: ctx 取消Context, src 源像素表面
// 返回: []byte 紧凑预乘RGBA8缓冲, error 取消错误
func unpackSurfaceRGBA8(ctx context.Context, src *Surface) ([]byte, error) {
	w, h := src.Width, src.Height
	out := make([]byte, w*h*4)
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		rowOff := y * w * 4
		for x := range w {
			pm := src.PixelPremulAt(x, y)
			o := rowOff + x*4
			out[o] = clampByte(float64(pm.R) * 255.0)
			out[o+1] = clampByte(float64(pm.G) * 255.0)
			out[o+2] = clampByte(float64(pm.B) * 255.0)
			out[o+3] = clampByte(float64(pm.A) * 255.0)
		}
	}
	return out, nil
}

// packRGBA8ToSurface 将紧凑预乘RGBA8字节缓冲写回任意目标格式表面并响应Context取消
// 入参: ctx 取消Context, dst 目标像素表面, rgba 紧凑预乘RGBA8缓冲
// 返回: error 取消错误
func packRGBA8ToSurface(ctx context.Context, dst *Surface, rgba []byte) error {
	w, h := dst.Width, dst.Height
	const inv255 = float32(1.0 / 255.0)
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		rowOff := y * w * 4
		for x := range w {
			o := rowOff + x*4
			dst.setPixelPremulRaw(x, y, Color{
				R: float32(rgba[o]) * inv255,
				G: float32(rgba[o+1]) * inv255,
				B: float32(rgba[o+2]) * inv255,
				A: float32(rgba[o+3]) * inv255,
			})
		}
	}
	return nil
}

// boxDivMul 计算高精度40位定点除法乘子，win>=65536时返回0表示回退整数除法
// 入参: win 窗口宽度
// 返回: uint64 定点乘子
func boxDivMul(win int) uint64 {
	if win < 65536 {
		return ((uint64(1) << 40) + uint64(win) - 1) / uint64(win)
	}
	return 0
}

// boxBlurHRGBA 对预乘RGBA8缓冲执行单趟水平一维滑动窗口盒式模糊（越界边缘复制）
// 入参: ctx 取消Context, src 源字节切片, srcStride 源行跨度, dst 目标字节切片, dstStride 目标行跨度, w 宽度, h 高度, p 盒滤参数
// 返回: error 取消错误
func boxBlurHRGBA(ctx context.Context, src []byte, srcStride int, dst []byte, dstStride, w, h int, p blurBoxPass) error {
	left, right := p.left, p.right
	win := uint32(left + right + 1)
	half := win >> 1
	mul := boxDivMul(int(win))
	lastX := w - 1
	lastOff := lastX * 4
	fastSpan := w > left+right+1
	midEnd := w - 1 - right
	limit := min(right, lastX)
	extra := uint32(right - limit)
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		sRow := src[y*srcStride : y*srcStride+w*4]
		dRow := dst[y*dstStride : y*dstStride+w*4]
		r0, g0, b0, a0 := uint32(sRow[0]), uint32(sRow[1]), uint32(sRow[2]), uint32(sRow[3])
		sr := r0 * uint32(left+1)
		sg := g0 * uint32(left+1)
		sb := b0 * uint32(left+1)
		sa := a0 * uint32(left+1)
		for k := 1; k <= limit; k++ {
			ix := k * 4
			sr += uint32(sRow[ix])
			sg += uint32(sRow[ix+1])
			sb += uint32(sRow[ix+2])
			sa += uint32(sRow[ix+3])
		}
		if extra > 0 {
			sr += uint32(sRow[lastOff]) * extra
			sg += uint32(sRow[lastOff+1]) * extra
			sb += uint32(sRow[lastOff+2]) * extra
			sa += uint32(sRow[lastOff+3]) * extra
		}
		if fastSpan {
			rL, gL, bL, aL := uint32(sRow[lastOff]), uint32(sRow[lastOff+1]), uint32(sRow[lastOff+2]), uint32(sRow[lastOff+3])
			dstLeft := dRow[:left*4]
			addLeft := sRow[(right+1)*4 : (left+right+1)*4]
			dstMid := dRow[left*4 : midEnd*4]
			addMid := sRow[(left+right+1)*4 : w*4]
			subMid := sRow[:len(dstMid)]
			dstRight := dRow[midEnd*4 : lastOff]
			subRight := sRow[(midEnd-left)*4 : (lastX-left)*4]
			if mul != 0 {
				for len(dstLeft) >= 4 && len(addLeft) >= 4 {
					px := uint32((uint64(sr+half)*mul)>>40) | uint32((uint64(sg+half)*mul)>>40)<<8 | uint32((uint64(sb+half)*mul)>>40)<<16 | uint32((uint64(sa+half)*mul)>>40)<<24
					binary.LittleEndian.PutUint32(dstLeft, px)
					sr += uint32(addLeft[0]) - r0
					sg += uint32(addLeft[1]) - g0
					sb += uint32(addLeft[2]) - b0
					sa += uint32(addLeft[3]) - a0
					dstLeft = dstLeft[4:]
					addLeft = addLeft[4:]
				}
				for len(dstMid) >= 4 && len(addMid) >= 4 && len(subMid) >= 4 {
					px := uint32((uint64(sr+half)*mul)>>40) | uint32((uint64(sg+half)*mul)>>40)<<8 | uint32((uint64(sb+half)*mul)>>40)<<16 | uint32((uint64(sa+half)*mul)>>40)<<24
					binary.LittleEndian.PutUint32(dstMid, px)
					sr += uint32(addMid[0]) - uint32(subMid[0])
					sg += uint32(addMid[1]) - uint32(subMid[1])
					sb += uint32(addMid[2]) - uint32(subMid[2])
					sa += uint32(addMid[3]) - uint32(subMid[3])
					dstMid = dstMid[4:]
					addMid = addMid[4:]
					subMid = subMid[4:]
				}
				for len(dstRight) >= 4 && len(subRight) >= 4 {
					px := uint32((uint64(sr+half)*mul)>>40) | uint32((uint64(sg+half)*mul)>>40)<<8 | uint32((uint64(sb+half)*mul)>>40)<<16 | uint32((uint64(sa+half)*mul)>>40)<<24
					binary.LittleEndian.PutUint32(dstRight, px)
					sr += rL - uint32(subRight[0])
					sg += gL - uint32(subRight[1])
					sb += bL - uint32(subRight[2])
					sa += aL - uint32(subRight[3])
					dstRight = dstRight[4:]
					subRight = subRight[4:]
				}
				px := uint32((uint64(sr+half)*mul)>>40) | uint32((uint64(sg+half)*mul)>>40)<<8 | uint32((uint64(sb+half)*mul)>>40)<<16 | uint32((uint64(sa+half)*mul)>>40)<<24
				binary.LittleEndian.PutUint32(dRow[lastOff:], px)
			} else {
				for len(dstLeft) >= 4 && len(addLeft) >= 4 {
					px := ((sr + half) / win) | ((sg+half)/win)<<8 | ((sb+half)/win)<<16 | ((sa+half)/win)<<24
					binary.LittleEndian.PutUint32(dstLeft, px)
					sr += uint32(addLeft[0]) - r0
					sg += uint32(addLeft[1]) - g0
					sb += uint32(addLeft[2]) - b0
					sa += uint32(addLeft[3]) - a0
					dstLeft = dstLeft[4:]
					addLeft = addLeft[4:]
				}
				for len(dstMid) >= 4 && len(addMid) >= 4 && len(subMid) >= 4 {
					px := ((sr + half) / win) | ((sg+half)/win)<<8 | ((sb+half)/win)<<16 | ((sa+half)/win)<<24
					binary.LittleEndian.PutUint32(dstMid, px)
					sr += uint32(addMid[0]) - uint32(subMid[0])
					sg += uint32(addMid[1]) - uint32(subMid[1])
					sb += uint32(addMid[2]) - uint32(subMid[2])
					sa += uint32(addMid[3]) - uint32(subMid[3])
					dstMid = dstMid[4:]
					addMid = addMid[4:]
					subMid = subMid[4:]
				}
				for len(dstRight) >= 4 && len(subRight) >= 4 {
					px := ((sr + half) / win) | ((sg+half)/win)<<8 | ((sb+half)/win)<<16 | ((sa+half)/win)<<24
					binary.LittleEndian.PutUint32(dstRight, px)
					sr += rL - uint32(subRight[0])
					sg += gL - uint32(subRight[1])
					sb += bL - uint32(subRight[2])
					sa += aL - uint32(subRight[3])
					dstRight = dstRight[4:]
					subRight = subRight[4:]
				}
				px := ((sr + half) / win) | ((sg+half)/win)<<8 | ((sb+half)/win)<<16 | ((sa+half)/win)<<24
				binary.LittleEndian.PutUint32(dRow[lastOff:], px)
			}
			continue
		}
		if mul != 0 {
			for x := range w {
				px := uint32((uint64(sr+half)*mul)>>40) | uint32((uint64(sg+half)*mul)>>40)<<8 | uint32((uint64(sb+half)*mul)>>40)<<16 | uint32((uint64(sa+half)*mul)>>40)<<24
				binary.LittleEndian.PutUint32(dRow[x*4:], px)
				if x < lastX {
					so := min(max(x-left, 0), lastX) * 4
					ao := min(max(x+right+1, 0), lastX) * 4
					sr += uint32(sRow[ao]) - uint32(sRow[so])
					sg += uint32(sRow[ao+1]) - uint32(sRow[so+1])
					sb += uint32(sRow[ao+2]) - uint32(sRow[so+2])
					sa += uint32(sRow[ao+3]) - uint32(sRow[so+3])
				}
			}
		} else {
			for x := range w {
				px := ((sr + half) / win) | ((sg+half)/win)<<8 | ((sb+half)/win)<<16 | ((sa+half)/win)<<24
				binary.LittleEndian.PutUint32(dRow[x*4:], px)
				if x < lastX {
					so := min(max(x-left, 0), lastX) * 4
					ao := min(max(x+right+1, 0), lastX) * 4
					sr += uint32(sRow[ao]) - uint32(sRow[so])
					sg += uint32(sRow[ao+1]) - uint32(sRow[so+1])
					sb += uint32(sRow[ao+2]) - uint32(sRow[so+2])
					sa += uint32(sRow[ao+3]) - uint32(sRow[so+3])
				}
			}
		}
	}
	return nil
}

// boxBlurVRGBA 使用行连续扫描与可复用累加器对预乘RGBA8缓冲执行单趟垂直盒式模糊（越界边缘复制）
// 入参: ctx 取消Context, src 源字节切片, srcStride 源行跨度, dst 目标字节切片, dstStride 目标行跨度, w 宽度, h 高度, p 盒滤参数, acc 行累加器
// 返回: error 取消错误
func boxBlurVRGBA(ctx context.Context, src []byte, srcStride int, dst []byte, dstStride, w, h int, p blurBoxPass, acc []uint32) error {
	left, right := p.left, p.right
	win := uint32(left + right + 1)
	half := win >> 1
	mul := boxDivMul(int(win))
	rowBytes := w * 4
	acc = acc[:rowBytes]
	lastY := h - 1
	s0 := src[:rowBytes]
	factor := uint32(left + 1)
	for i := range rowBytes {
		acc[i] = uint32(s0[i]) * factor
	}
	limit := min(right, lastY)
	for k := 1; k <= limit; k++ {
		sk := src[k*srcStride : k*srcStride+rowBytes]
		for i := range rowBytes {
			acc[i] += uint32(sk[i])
		}
	}
	if extra := right - limit; extra > 0 {
		sLast := src[lastY*srcStride : lastY*srcStride+rowBytes]
		ex := uint32(extra)
		for i := range rowBytes {
			acc[i] += uint32(sLast[i]) * ex
		}
	}
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		dRow := dst[y*dstStride : y*dstStride+rowBytes]
		if mul != 0 {
			for i := range rowBytes {
				dRow[i] = uint8((uint64(acc[i]+half) * mul) >> 40)
			}
		} else {
			for i := range rowBytes {
				dRow[i] = uint8((acc[i] + half) / win)
			}
		}
		if y == lastY {
			break
		}
		sy := min(max(y-left, 0), lastY)
		ay := min(max(y+right+1, 0), lastY)
		if sy != ay {
			sSub := src[sy*srcStride : sy*srcStride+rowBytes]
			sAdd := src[ay*srcStride : ay*srcStride+rowBytes]
			for i := range rowBytes {
				acc[i] += uint32(sAdd[i]) - uint32(sSub[i])
			}
		}
	}
	return nil
}

// boxBlur3PassRGBA 利用可复用临时缓冲对预乘RGBA8平面执行三趟可分离盒式高斯近似模糊（越界边缘复制）
// 入参: ctx 取消Context, src 源字节切片, srcStride 源行跨度, dst 目标字节切片, dstStride 目标行跨度, w 宽度, h 高度, passes 三趟参数, sc 临时工作缓冲
// 返回: error 取消错误
func boxBlur3PassRGBA(ctx context.Context, src []byte, srcStride int, dst []byte, dstStride, w, h int, passes [3]blurBoxPass, sc *filterScratch) error {
	var active [3]blurBoxPass
	n := 0
	for _, p := range passes {
		if p.left > 0 || p.right > 0 {
			active[n] = p
			n++
		}
	}
	if n == 0 {
		copyRGBA8Rows(dst, dstStride, src, srcStride, w, h)
		return nil
	}
	compactStride := w * 4
	totalBytes := compactStride * h
	tmpH := ensureSlice(&sc.buf0, totalBytes)
	acc := ensureSlice(&sc.acc, compactStride)
	var tmpV []byte
	if n > 1 {
		tmpV = ensureSlice(&sc.buf1, totalBytes)
	}
	curSrc, curStride := src, srcStride
	for i := range n - 1 {
		p := active[i]
		if err := boxBlurHRGBA(ctx, curSrc, curStride, tmpH, compactStride, w, h, p); err != nil {
			return err
		}
		if err := boxBlurVRGBA(ctx, tmpH, compactStride, tmpV, compactStride, w, h, p, acc); err != nil {
			return err
		}
		curSrc, curStride = tmpV, compactStride
	}
	last := active[n-1]
	if err := boxBlurHRGBA(ctx, curSrc, curStride, tmpH, compactStride, w, h, last); err != nil {
		return err
	}
	return boxBlurVRGBA(ctx, tmpH, compactStride, dst, dstStride, w, h, last, acc)
}

// boxBlurHAlpha 对单通道Alpha8缓冲执行单趟水平一维滑动窗口盒式模糊（越界补零）
// 入参: ctx 取消Context, src 源Alpha切片, dst 目标Alpha切片, w 宽度, h 高度, p 盒滤参数
// 返回: error 取消错误
func boxBlurHAlpha(ctx context.Context, src, dst []byte, w, h int, p blurBoxPass) error {
	left, right := p.left, p.right
	win := uint32(left + right + 1)
	half := win >> 1
	mul := boxDivMul(int(win))
	lastX := w - 1
	fastSpan := w > left+right+1
	midEnd := w - 1 - right
	limit := min(right, lastX)
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		sRow := src[y*w : y*w+w]
		dRow := dst[y*w : y*w+w]
		var sum uint32
		for k := 0; k <= limit; k++ {
			sum += uint32(sRow[k])
		}
		if fastSpan {
			dstLeft := dRow[:left]
			addLeft := sRow[right+1 : left+right+1]
			dstMid := dRow[left:midEnd]
			addMid := sRow[left+right+1 : w]
			subMid := sRow[:len(dstMid)]
			dstRight := dRow[midEnd:lastX]
			subRight := sRow[midEnd-left : lastX-left]
			if mul != 0 {
				for len(dstLeft) > 0 && len(addLeft) > 0 {
					dstLeft[0] = uint8((uint64(sum+half) * mul) >> 40)
					sum += uint32(addLeft[0])
					dstLeft = dstLeft[1:]
					addLeft = addLeft[1:]
				}
				for len(dstMid) > 0 && len(addMid) > 0 && len(subMid) > 0 {
					dstMid[0] = uint8((uint64(sum+half) * mul) >> 40)
					sum += uint32(addMid[0]) - uint32(subMid[0])
					dstMid = dstMid[1:]
					addMid = addMid[1:]
					subMid = subMid[1:]
				}
				for len(dstRight) > 0 && len(subRight) > 0 {
					dstRight[0] = uint8((uint64(sum+half) * mul) >> 40)
					sum -= uint32(subRight[0])
					dstRight = dstRight[1:]
					subRight = subRight[1:]
				}
				dRow[lastX] = uint8((uint64(sum+half) * mul) >> 40)
			} else {
				for len(dstLeft) > 0 && len(addLeft) > 0 {
					dstLeft[0] = uint8((sum + half) / win)
					sum += uint32(addLeft[0])
					dstLeft = dstLeft[1:]
					addLeft = addLeft[1:]
				}
				for len(dstMid) > 0 && len(addMid) > 0 && len(subMid) > 0 {
					dstMid[0] = uint8((sum + half) / win)
					sum += uint32(addMid[0]) - uint32(subMid[0])
					dstMid = dstMid[1:]
					addMid = addMid[1:]
					subMid = subMid[1:]
				}
				for len(dstRight) > 0 && len(subRight) > 0 {
					dstRight[0] = uint8((sum + half) / win)
					sum -= uint32(subRight[0])
					dstRight = dstRight[1:]
					subRight = subRight[1:]
				}
				dRow[lastX] = uint8((sum + half) / win)
			}
			continue
		}
		if mul != 0 {
			for x := range w {
				dRow[x] = uint8((uint64(sum+half) * mul) >> 40)
				if x < lastX {
					if addX := x + right + 1; addX < w {
						sum += uint32(sRow[addX])
					}
					if subX := x - left; subX >= 0 {
						sum -= uint32(sRow[subX])
					}
				}
			}
		} else {
			for x := range w {
				dRow[x] = uint8((sum + half) / win)
				if x < lastX {
					if addX := x + right + 1; addX < w {
						sum += uint32(sRow[addX])
					}
					if subX := x - left; subX >= 0 {
						sum -= uint32(sRow[subX])
					}
				}
			}
		}
	}
	return nil
}

// boxBlurVAlpha 使用行连续扫描与可复用累加器对单通道Alpha8缓冲执行单趟垂直盒式模糊（越界补零）
// 入参: ctx 取消Context, src 源Alpha切片, dst 目标Alpha切片, w 宽度, h 高度, p 盒滤参数, acc 行累加器
// 返回: error 取消错误
func boxBlurVAlpha(ctx context.Context, src, dst []byte, w, h int, p blurBoxPass, acc []uint32) error {
	left, right := p.left, p.right
	win := uint32(left + right + 1)
	half := win >> 1
	mul := boxDivMul(int(win))
	acc = acc[:w]
	lastY := h - 1
	clear(acc)
	limit := min(right, lastY)
	for k := 0; k <= limit; k++ {
		sk := src[k*w : k*w+w]
		for i := range w {
			acc[i] += uint32(sk[i])
		}
	}
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		dRow := dst[y*w : y*w+w]
		if mul != 0 {
			for i := range w {
				dRow[i] = uint8((uint64(acc[i]+half) * mul) >> 40)
			}
		} else {
			for i := range w {
				dRow[i] = uint8((acc[i] + half) / win)
			}
		}
		if y == lastY {
			break
		}
		subY := y - left
		addY := y + right + 1
		hasSub := subY >= 0
		hasAdd := addY < h
		if hasSub && hasAdd {
			sSub := src[subY*w : subY*w+w]
			sAdd := src[addY*w : addY*w+w]
			for i := range w {
				acc[i] += uint32(sAdd[i]) - uint32(sSub[i])
			}
		} else if hasAdd {
			sAdd := src[addY*w : addY*w+w]
			for i := range w {
				acc[i] += uint32(sAdd[i])
			}
		} else if hasSub {
			sSub := src[subY*w : subY*w+w]
			for i := range w {
				acc[i] -= uint32(sSub[i])
			}
		}
	}
	return nil
}

// boxBlur3PassAlpha 利用2块可复用字节缓冲乒乓复用对单通道Alpha8执行三趟盒式高斯近似模糊（越界补零）
// 入参: ctx 取消Context, srcAlpha 源Alpha切片（存于buf0）, w 宽度, h 高度, passes 三趟参数, sc 临时工作缓冲
// 返回: []byte 模糊结果Alpha切片, error 取消错误
func boxBlur3PassAlpha(ctx context.Context, srcAlpha []byte, w, h int, passes [3]blurBoxPass, sc *filterScratch) ([]byte, error) {
	var active [3]blurBoxPass
	n := 0
	for _, p := range passes {
		if p.left > 0 || p.right > 0 {
			active[n] = p
			n++
		}
	}
	if n == 0 {
		return srcAlpha, nil
	}
	tmpH := ensureSlice(&sc.buf1, w*h)
	acc := ensureSlice(&sc.acc, w)
	for i := range n {
		p := active[i]
		if err := boxBlurHAlpha(ctx, srcAlpha, tmpH, w, h, p); err != nil {
			return nil, err
		}
		if err := boxBlurVAlpha(ctx, tmpH, srcAlpha, w, h, p, acc); err != nil {
			return nil, err
		}
	}
	return srcAlpha, nil
}

// extractShiftedAlphaRGBA8 从预乘RGBA8缓冲按整数或亚像素平移提取单通道Alpha平面（越界填0）
// 入参: ctx 取消Context, src 源RGBA8字节切片, srcStride 源行跨度, dst 目标Alpha8切片, w 宽度, h 高度, dx 水平偏移, dy 垂直偏移
// 返回: error 取消错误
func extractShiftedAlphaRGBA8(ctx context.Context, src []byte, srcStride int, dst []byte, w, h int, dx, dy float64) error {
	if !(math.Abs(dx) < float64(w+1) && math.Abs(dy) < float64(h+1)) {
		clear(dst[:w*h])
		return nil
	}
	if dx == 0 && dy == 0 {
		for y := range h {
			if y&63 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			sRow := src[y*srcStride:]
			dRow := dst[y*w : y*w+w]
			for x := range w {
				dRow[x] = sRow[x*4+3]
			}
		}
		return nil
	}
	if dx == math.Trunc(dx) && dy == math.Trunc(dy) {
		ix, iy := int(dx), int(dy)
		xStart := max(0, ix)
		xEnd := min(w, w+ix)
		for y := range h {
			if y&63 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			dRow := dst[y*w : y*w+w]
			sy := y - iy
			if sy < 0 || sy >= h || xStart >= xEnd {
				clear(dRow)
				continue
			}
			if xStart > 0 {
				clear(dRow[:xStart])
			}
			if xEnd < w {
				clear(dRow[xEnd:])
			}
			sRow := src[sy*srcStride:]
			for x := xStart; x < xEnd; x++ {
				dRow[x] = sRow[(x-ix)*4+3]
			}
		}
		return nil
	}
	ox := int(math.Floor(-dx))
	oy := int(math.Floor(-dy))
	tx := -dx - float64(ox)
	ty := -dy - float64(oy)
	if tx >= 1 {
		ox++
		tx = 0
	}
	if ty >= 1 {
		oy++
		ty = 0
	}
	wx1 := uint32(math.Round(tx * 256.0))
	wx0 := 256 - wx1
	wy1 := uint32(math.Round(ty * 256.0))
	wy0 := 256 - wy1
	w00, w10, w01, w11 := wx0*wy0, wx1*wy0, wx0*wy1, wx1*wy1
	leftEdge := -ox - 1
	rightEdge := w - 1 - ox
	zeroLeftEnd := min(w, max(0, leftEdge))
	zeroRightStart := max(0, min(w, rightEdge+1))
	safeStart := max(0, -ox)
	safeEnd := min(w, rightEdge)
	lastAlphaOff := (w-1)*4 + 3
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		dRow := dst[y*w : y*w+w]
		y0 := y + oy
		y1 := y0 + 1
		var r0, r1 []byte
		if y0 >= 0 && y0 < h {
			r0 = src[y0*srcStride : y0*srcStride+w*4]
		}
		if y1 >= 0 && y1 < h {
			r1 = src[y1*srcStride : y1*srcStride+w*4]
		}
		if r0 == nil && r1 == nil {
			clear(dRow)
			continue
		}
		if zeroLeftEnd > 0 {
			clear(dRow[:zeroLeftEnd])
		}
		if zeroRightStart < w {
			clear(dRow[zeroRightStart:])
		}
		if leftEdge >= 0 && leftEdge < w {
			sum := uint32(32768)
			if r0 != nil {
				sum += uint32(r0[3]) * w10
			}
			if r1 != nil {
				sum += uint32(r1[3]) * w11
			}
			dRow[leftEdge] = uint8(sum >> 16)
		}
		if safeStart < safeEnd {
			dMid := dRow[safeStart:safeEnd]
			sStart := (safeStart + ox) * 4
			sEnd := (safeEnd + ox + 1) * 4
			if r0 != nil && r1 != nil {
				r0Cur := r0[sStart:sEnd]
				r1Cur := r1[sStart:sEnd]
				for len(dMid) > 0 && len(r0Cur) >= 8 && len(r1Cur) >= 8 {
					dMid[0] = uint8((uint32(r0Cur[3])*w00 + uint32(r0Cur[7])*w10 + uint32(r1Cur[3])*w01 + uint32(r1Cur[7])*w11 + 32768) >> 16)
					dMid = dMid[1:]
					r0Cur = r0Cur[4:]
					r1Cur = r1Cur[4:]
				}
			} else if r0 != nil {
				r0Cur := r0[sStart:sEnd]
				for len(dMid) > 0 && len(r0Cur) >= 8 {
					dMid[0] = uint8((uint32(r0Cur[3])*w00 + uint32(r0Cur[7])*w10 + 32768) >> 16)
					dMid = dMid[1:]
					r0Cur = r0Cur[4:]
				}
			} else {
				r1Cur := r1[sStart:sEnd]
				for len(dMid) > 0 && len(r1Cur) >= 8 {
					dMid[0] = uint8((uint32(r1Cur[3])*w01 + uint32(r1Cur[7])*w11 + 32768) >> 16)
					dMid = dMid[1:]
					r1Cur = r1Cur[4:]
				}
			}
		}
		if rightEdge >= 0 && rightEdge < w {
			sum := uint32(32768)
			if r0 != nil {
				sum += uint32(r0[lastAlphaOff]) * w00
			}
			if r1 != nil {
				sum += uint32(r1[lastAlphaOff]) * w01
			}
			dRow[rightEdge] = uint8(sum >> 16)
		}
	}
	return nil
}

// composeShadowOverRGBA8 将着色后的投影或外发光层与源预乘RGBA8按SrcOver合成（或仅输出阴影/光晕）
// 入参: ctx 取消Context, src 源RGBA8字节切片, srcStride 源行跨度, maskAlpha 模糊后的单通道Alpha切片, dst 目标RGBA8字节切片, dstStride 目标行跨度, w 宽度, h 高度, lut 256级打包预乘查找表, effectOnly 是否仅输出阴影或光晕
// 返回: error 取消错误
func composeShadowOverRGBA8(ctx context.Context, src []byte, srcStride int, maskAlpha, dst []byte, dstStride, w, h int, lut *[256]uint32, effectOnly bool) error {
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		mRow := maskAlpha[y*w : y*w+w]
		dRow := dst[y*dstStride : y*dstStride+w*4]
		if effectOnly {
			for x := range w {
				binary.LittleEndian.PutUint32(dRow[x*4:], lut[mRow[x]])
			}
			continue
		}
		sRow := src[y*srcStride : y*srcStride+w*4]
		for x := range w {
			o := x * 4
			sPx := binary.LittleEndian.Uint32(sRow[o:])
			sa := sPx >> 24
			if sa == 255 {
				binary.LittleEndian.PutUint32(dRow[o:], sPx)
				continue
			}
			shPx := lut[mRow[x]]
			if sa == 0 {
				binary.LittleEndian.PutUint32(dRow[o:], shPx)
				continue
			}
			if shPx>>24 == 0 {
				binary.LittleEndian.PutUint32(dRow[o:], sPx)
				continue
			}
			inv := 255 - sa
			sr, sg, sb := sPx&0xFF, (sPx>>8)&0xFF, (sPx>>16)&0xFF
			hr, hg, hb, ha := shPx&0xFF, (shPx>>8)&0xFF, (shPx>>16)&0xFF, shPx>>24
			outR := min(255, sr+div255(hr*inv))
			outG := min(255, sg+div255(hg*inv))
			outB := min(255, sb+div255(hb*inv))
			outA := min(255, sa+div255(ha*inv))
			binary.LittleEndian.PutUint32(dRow[o:], outR|outG<<8|outB<<16|outA<<24)
		}
	}
	return nil
}

// composeInnerShadowRGBA8 将反相模糊后的内阴影按SrcAtop精确合成到源预乘RGBA8像素内部
// 入参: ctx 取消Context, src 源RGBA8字节切片, srcStride 源行跨度, blurAlpha 偏移模糊后的源Alpha切片, dst 目标RGBA8字节切片, dstStride 目标行跨度, w 宽度, h 高度, lut 256级打包预乘查找表
// 返回: error 取消错误
func composeInnerShadowRGBA8(ctx context.Context, src []byte, srcStride int, blurAlpha, dst []byte, dstStride, w, h int, lut *[256]uint32) error {
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		sRow := src[y*srcStride : y*srcStride+w*4]
		bRow := blurAlpha[y*w : y*w+w]
		dRow := dst[y*dstStride : y*dstStride+w*4]
		for x := range w {
			o := x * 4
			sPx := binary.LittleEndian.Uint32(sRow[o:])
			sa := sPx >> 24
			if sa == 0 {
				binary.LittleEndian.PutUint32(dRow[o:], 0)
				continue
			}
			shMask := 255 - bRow[x]
			if shMask == 0 {
				binary.LittleEndian.PutUint32(dRow[o:], sPx)
				continue
			}
			shPx := lut[shMask]
			ha := shPx >> 24
			if ha == 0 {
				binary.LittleEndian.PutUint32(dRow[o:], sPx)
				continue
			}
			invH := 255 - ha
			sr, sg, sb := sPx&0xFF, (sPx>>8)&0xFF, (sPx>>16)&0xFF
			hr, hg, hb := shPx&0xFF, (shPx>>8)&0xFF, (shPx>>16)&0xFF
			outR := min(sa, div255(hr*sa+sr*invH))
			outG := min(sa, div255(hg*sa+sg*invH))
			outB := min(sa, div255(hb*sa+sb*invH))
			binary.LittleEndian.PutUint32(dRow[o:], outR|outG<<8|outB<<16|sa<<24)
		}
	}
	return nil
}

// applySoftEdgeRGBA8 通过全行主序Felzenszwalb-Huttenlocher精确二维欧氏距离变换对预乘RGBA8执行Alpha边缘腐蚀羽化
// 入参: ctx 取消Context, src 源RGBA8字节切片, srcStride 源行跨度, dst 目标RGBA8字节切片, dstStride 目标行跨度, w 宽度, h 高度, radius 柔边羽化半径, sc 临时工作缓冲
// 返回: error 取消错误
func applySoftEdgeRGBA8(ctx context.Context, src []byte, srcStride int, dst []byte, dstStride, w, h int, radius float64, sc *filterScratch) error {
	maxDim := max(w, h) + 1
	limit := maxDim
	if c := math.Ceil(radius) + 2; c < float64(maxDim) {
		limit = int(c)
	}
	limit32 := int32(limit)
	limitSq := int32(min(int64(limit)*int64(limit), int64(math.MaxInt32/2)))
	distSq := ensureSlice(&sc.distSq, w*h)
	sRow0 := src[:w*4]
	dRow0 := distSq[:w]
	for x := range w {
		if sRow0[x*4+3] == 0 {
			dRow0[x] = 0
		} else {
			dRow0[x] = 1
		}
	}
	for y := 1; y < h; y++ {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		sRow := src[y*srcStride : y*srcStride+w*4]
		prevRow := distSq[(y-1)*w : y*w]
		dRow := distSq[y*w : y*w+w]
		for x := range w {
			if sRow[x*4+3] == 0 {
				dRow[x] = 0
				continue
			}
			d := prevRow[x]
			if d < limit32 {
				d++
			}
			dRow[x] = d
		}
	}
	colDist := ensureSlice(&sc.edtV, w)
	clear(colDist)
	for y := h - 1; y >= 0; y-- {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		sRow := src[y*srcStride : y*srcStride+w*4]
		dRow := distSq[y*w : y*w+w]
		for x := range w {
			if sRow[x*4+3] == 0 {
				colDist[x] = 0
				dRow[x] = 0
				continue
			}
			d := colDist[x]
			if d < limit {
				d++
			}
			colDist[x] = d
			cur := int(dRow[x])
			if d < cur {
				cur = d
			}
			if cur >= limit {
				dRow[x] = limitSq
			} else {
				dRow[x] = int32(cur * cur)
			}
		}
	}
	n := w + 2
	v := ensureSlice(&sc.edtV, n)
	z := ensureSlice(&sc.edtZ, n+1)
	f := ensureSlice(&sc.edtF, n)
	invRad := 1.0 / radius
	maxD := radius + 0.5
	maxDSq := maxD * maxD
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		dRow := distSq[y*w : y*w+w]
		f[0] = 0
		for x := range w {
			f[x+1] = float64(dRow[x])
		}
		f[w+1] = 0
		k := 0
		v[0] = 0
		z[0] = math.Inf(-1)
		z[1] = math.Inf(1)
		for q := 1; q < n; q++ {
			fq := f[q] + float64(q)*float64(q)
			var s float64
			for {
				vk := v[k]
				s = (fq - (f[vk] + float64(vk)*float64(vk))) / float64(2*(q-vk))
				if s > z[k] {
					break
				}
				k--
			}
			k++
			v[k] = q
			z[k] = s
			z[k+1] = math.Inf(1)
		}
		k = 0
		sRow := src[y*srcStride : y*srcStride+w*4]
		outRow := dst[y*dstStride : y*dstStride+w*4]
		for x := range w {
			q := x + 1
			for z[k+1] < float64(q) {
				k++
			}
			vk := v[k]
			dq := float64(q - vk)
			d2 := dq*dq + f[vk]
			o := x * 4
			if d2 >= maxDSq {
				binary.LittleEndian.PutUint32(outRow[o:], binary.LittleEndian.Uint32(sRow[o:]))
				continue
			}
			if d2 <= 0 {
				binary.LittleEndian.PutUint32(outRow[o:], 0)
				continue
			}
			factor := (math.Sqrt(d2) - 0.5) * invRad
			scale := uint32(clampByte(factor * 255.0))
			if scale == 0 {
				binary.LittleEndian.PutUint32(outRow[o:], 0)
				continue
			}
			if scale == 255 {
				binary.LittleEndian.PutUint32(outRow[o:], binary.LittleEndian.Uint32(sRow[o:]))
				continue
			}
			sPx := binary.LittleEndian.Uint32(sRow[o:])
			outR := div255((sPx & 0xFF) * scale)
			outG := div255(((sPx >> 8) & 0xFF) * scale)
			outB := div255(((sPx >> 16) & 0xFF) * scale)
			outA := div255((sPx >> 24) * scale)
			binary.LittleEndian.PutUint32(outRow[o:], outR|outG<<8|outB<<16|outA<<24)
		}
	}
	return nil
}

// applyRGBA8FilterBridge 统一包装RGBA8快路径与任意非RGBA8像素格式的通用滤镜桥接
// 入参: ctx 取消Context, src 源像素表面, fn 核心RGBA8滤镜处理回调
// 返回: *Surface 滤镜结果表面, error 参数或取消错误
func applyRGBA8FilterBridge(ctx context.Context, src *Surface, fn func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error) (*Surface, error) {
	if !src.valid() {
		return nil, ErrInvalid
	}
	ctx = filterContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dst, err := NewSurface(src.Width, src.Height, src.Format, src.Space)
	if err != nil {
		return nil, err
	}
	sc := acquireFilterScratch()
	defer releaseFilterScratch(sc)
	if src.Format == PixelRGBA8Premul {
		if err := fn(ctx, src.Data, src.Stride, dst.Data, dst.Stride, src.Width, src.Height, sc); err != nil {
			return nil, err
		}
		return dst, nil
	}
	srcRGBA, err := unpackSurfaceRGBA8(ctx, src)
	if err != nil {
		return nil, err
	}
	dstRGBA := make([]byte, src.Width*src.Height*4)
	if err := fn(ctx, srcRGBA, src.Width*4, dstRGBA, src.Width*4, src.Width, src.Height, sc); err != nil {
		return nil, err
	}
	if err := packRGBA8ToSurface(ctx, dst, dstRGBA); err != nil {
		return nil, err
	}
	return dst, nil
}

// FilterMargin 返回三趟盒式高斯模糊所需的邻域像素边距
// 返回: int 邻域边距像素数
func (f BlurFilter) FilterMargin() int {
	_, margin := blurBoxPasses(f.Radius)
	return margin
}

// Apply 对输入表面执行三趟可分离盒式高斯近似模糊并返回新表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 模糊结果表面, error 参数或取消错误
func (f BlurFilter) Apply(ctx context.Context, src *Surface) (*Surface, error) {
	passes, _ := blurBoxPasses(f.Radius)
	return applyRGBA8FilterBridge(ctx, src, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
		return boxBlur3PassRGBA(ctx, srcRGBA, srcStride, dstRGBA, dstStride, w, h, passes, sc)
	})
}

// FilterMargin 返回投影偏移与模糊叠加后的最大邻域像素边距
// 返回: int 邻域边距像素数
func (f DropShadowFilter) FilterMargin() int {
	_, bm := blurBoxPasses(f.Radius)
	dx, dy := sanitizeFiniteFloat(f.DX), sanitizeFiniteFloat(f.DY)
	return min(bm+clampFilterMargin(max(math.Abs(dx), math.Abs(dy))), filterMaxMargin)
}

// Apply 对输入表面生成偏移模糊投影并按ShadowOnly选项合成原图后返回新表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 投影结果表面, error 参数或取消错误
func (f DropShadowFilter) Apply(ctx context.Context, src *Surface) (*Surface, error) {
	passes, _ := blurBoxPasses(f.Radius)
	dx, dy := sanitizeFiniteFloat(f.DX), sanitizeFiniteFloat(f.DY)
	lut := buildTintPremulLUT(f.Color)
	return applyRGBA8FilterBridge(ctx, src, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
		alphaSrc := ensureSlice(&sc.buf0, w*h)
		if err := extractShiftedAlphaRGBA8(ctx, srcRGBA, srcStride, alphaSrc, w, h, dx, dy); err != nil {
			return err
		}
		blurred, err := boxBlur3PassAlpha(ctx, alphaSrc, w, h, passes, sc)
		if err != nil {
			return err
		}
		return composeShadowOverRGBA8(ctx, srcRGBA, srcStride, blurred, dstRGBA, dstStride, w, h, &lut, f.ShadowOnly)
	})
}

// FilterMargin 返回内阴影偏移与模糊叠加后的最大邻域像素边距
// 返回: int 邻域边距像素数
func (f InnerShadowFilter) FilterMargin() int {
	_, bm := blurBoxPasses(f.Radius)
	dx, dy := sanitizeFiniteFloat(f.DX), sanitizeFiniteFloat(f.DY)
	return min(bm+clampFilterMargin(max(math.Abs(dx), math.Abs(dy))), filterMaxMargin)
}

// Apply 对输入表面计算偏移反相模糊内阴影并按SrcAtop裁剪合入源形状内部后返回新表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 内阴影结果表面, error 参数或取消错误
func (f InnerShadowFilter) Apply(ctx context.Context, src *Surface) (*Surface, error) {
	passes, _ := blurBoxPasses(f.Radius)
	dx, dy := sanitizeFiniteFloat(f.DX), sanitizeFiniteFloat(f.DY)
	lut := buildTintPremulLUT(f.Color)
	return applyRGBA8FilterBridge(ctx, src, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
		alphaSrc := ensureSlice(&sc.buf0, w*h)
		if err := extractShiftedAlphaRGBA8(ctx, srcRGBA, srcStride, alphaSrc, w, h, dx, dy); err != nil {
			return err
		}
		blurred, err := boxBlur3PassAlpha(ctx, alphaSrc, w, h, passes, sc)
		if err != nil {
			return err
		}
		return composeInnerShadowRGBA8(ctx, srcRGBA, srcStride, blurred, dstRGBA, dstStride, w, h, &lut)
	})
}

// FilterMargin 返回外发光模糊所需的邻域像素边距
// 返回: int 邻域边距像素数
func (f GlowFilter) FilterMargin() int {
	_, margin := blurBoxPasses(f.Radius)
	return margin
}

// Apply 对输入表面生成源Alpha模糊光晕并按GlowOnly选项合成原图后返回新表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 外发光结果表面, error 参数或取消错误
func (f GlowFilter) Apply(ctx context.Context, src *Surface) (*Surface, error) {
	passes, _ := blurBoxPasses(f.Radius)
	lut := buildTintPremulLUT(f.Color)
	return applyRGBA8FilterBridge(ctx, src, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
		alphaSrc := ensureSlice(&sc.buf0, w*h)
		if err := extractShiftedAlphaRGBA8(ctx, srcRGBA, srcStride, alphaSrc, w, h, 0, 0); err != nil {
			return err
		}
		blurred, err := boxBlur3PassAlpha(ctx, alphaSrc, w, h, passes, sc)
		if err != nil {
			return err
		}
		return composeShadowOverRGBA8(ctx, srcRGBA, srcStride, blurred, dstRGBA, dstStride, w, h, &lut, f.GlowOnly)
	})
}

// FilterMargin 返回柔边距离羽化所需的邻域像素边距
// 返回: int 邻域边距像素数
func (f SoftEdgeFilter) FilterMargin() int {
	if !(f.Radius > 0) || f.Radius-f.Radius != 0 {
		return 0
	}
	return clampFilterMargin(f.Radius + 0.5)
}

// Apply 对输入表面执行基于精确欧氏距离场的Alpha向内羽化并返回新表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 柔边结果表面, error 参数或取消错误
func (f SoftEdgeFilter) Apply(ctx context.Context, src *Surface) (*Surface, error) {
	return applyRGBA8FilterBridge(ctx, src, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
		if !(f.Radius > 0) || f.Radius-f.Radius != 0 {
			copyRGBA8Rows(dstRGBA, dstStride, srcRGBA, srcStride, w, h)
			return nil
		}
		return applySoftEdgeRGBA8(ctx, srcRGBA, srcStride, dstRGBA, dstStride, w, h, f.Radius, sc)
	})
}

// FilterMargin 返回0声明逐像素点滤镜以启用多核瓦片并发渲染
// 返回: int 邻域边距（恒为0）
func (f ColorMatrixFilter) FilterMargin() int {
	return 0
}

// Apply 对输入表面在非预乘归一化RGBA空间逐像素应用5x4色彩矩阵并重新预乘返回新表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 色彩变换结果表面, error 参数或取消错误
func (f ColorMatrixFilter) Apply(ctx context.Context, src *Surface) (*Surface, error) {
	if !src.valid() {
		return nil, ErrInvalid
	}
	ctx = filterContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dst, err := NewSurface(src.Width, src.Height, src.Format, src.Space)
	if err != nil {
		return nil, err
	}
	m := f.Matrix
	w, h := src.Width, src.Height
	if src.Format == PixelRGBA8Premul {
		const inv255 = 1.0 / 255.0
		var zeroPx uint32
		if m[19] > 0 {
			za := clampUnit64(m[19])
			zr := clampUnit64(m[4]) * za
			zg := clampUnit64(m[9]) * za
			zb := clampUnit64(m[14]) * za
			zeroPx = uint32(uint8(zr*255.0+0.5)) | uint32(uint8(zg*255.0+0.5))<<8 | uint32(uint8(zb*255.0+0.5))<<16 | uint32(uint8(za*255.0+0.5))<<24
		}
		m0s, m1s, m2s := m[0]*inv255, m[1]*inv255, m[2]*inv255
		m5s, m6s, m7s := m[5]*inv255, m[6]*inv255, m[7]*inv255
		m10s, m11s, m12s := m[10]*inv255, m[11]*inv255, m[12]*inv255
		m15s, m16s, m17s := m[15]*inv255, m[16]*inv255, m[17]*inv255
		rOff1, gOff1, bOff1, aOff1 := m[3]+m[4], m[8]+m[9], m[13]+m[14], m[18]+m[19]
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			sRow := src.Data[y*src.Stride : y*src.Stride+w*4]
			dRow := dst.Data[y*dst.Stride : y*dst.Stride+w*4]
			for x := range w {
				o := x * 4
				sa := sRow[o+3]
				if sa == 0 {
					if zeroPx != 0 {
						binary.LittleEndian.PutUint32(dRow[o:], zeroPx)
					}
					continue
				}
				var nr, ng, nb, na float64
				if sa == 255 {
					sr, sg, sb := float64(sRow[o]), float64(sRow[o+1]), float64(sRow[o+2])
					nr = m0s*sr + m1s*sg + m2s*sb + rOff1
					ng = m5s*sr + m6s*sg + m7s*sb + gOff1
					nb = m10s*sr + m11s*sg + m12s*sb + bOff1
					na = m15s*sr + m16s*sg + m17s*sb + aOff1
				} else {
					invA := filterInvAlphaLUT[sa]
					sr := min(float64(sRow[o])*invA, 1)
					sg := min(float64(sRow[o+1])*invA, 1)
					sb := min(float64(sRow[o+2])*invA, 1)
					a := float64(sa) * inv255
					nr = m[0]*sr + m[1]*sg + m[2]*sb + m[3]*a + m[4]
					ng = m[5]*sr + m[6]*sg + m[7]*sb + m[8]*a + m[9]
					nb = m[10]*sr + m[11]*sg + m[12]*sb + m[13]*a + m[14]
					na = m[15]*sr + m[16]*sg + m[17]*sb + m[18]*a + m[19]
				}
				if !(na > 0) {
					continue
				}
				if na > 1 {
					na = 1
				}
				nr = clampUnit64(nr) * na
				ng = clampUnit64(ng) * na
				nb = clampUnit64(nb) * na
				outR := uint32(uint8(nr*255.0 + 0.5))
				outG := uint32(uint8(ng*255.0 + 0.5))
				outB := uint32(uint8(nb*255.0 + 0.5))
				outA := uint32(uint8(na*255.0 + 0.5))
				binary.LittleEndian.PutUint32(dRow[o:], outR|outG<<8|outB<<16|outA<<24)
			}
		}
		return dst, nil
	}
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		for x := range w {
			pm := src.PixelPremulAt(x, y)
			var sr, sg, sb, a float64
			if pm.A > 0 {
				a = float64(clampUnit32(pm.A))
				invA := 1.0 / float64(pm.A)
				sr = min(max(float64(pm.R)*invA, 0), 1)
				sg = min(max(float64(pm.G)*invA, 0), 1)
				sb = min(max(float64(pm.B)*invA, 0), 1)
			}
			nr := m[0]*sr + m[1]*sg + m[2]*sb + m[3]*a + m[4]
			ng := m[5]*sr + m[6]*sg + m[7]*sb + m[8]*a + m[9]
			nb := m[10]*sr + m[11]*sg + m[12]*sb + m[13]*a + m[14]
			na := m[15]*sr + m[16]*sg + m[17]*sb + m[18]*a + m[19]
			na = clampUnit64(na)
			nr = clampUnit64(nr) * na
			ng = clampUnit64(ng) * na
			nb = clampUnit64(nb) * na
			dst.setPixelPremulRaw(x, y, Color{R: float32(nr), G: float32(ng), B: float32(nb), A: float32(na)})
		}
	}
	return dst, nil
}
