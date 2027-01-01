// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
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
	"runtime"
	"sync"
)

// 滤镜临时缓冲上限、跨平台安全边距上限、单趟盒式模糊最大窗口宽度与并发阈值常量
const (
	filterScratchMaxBytes      = 4 << 20
	filterMaxMargin            = math.MaxInt32 / 8
	blurMaxBoxWidth            = 1 << 23
	filterParallelMinPixels    = 65536
	filterColorMatrixMinPixels = 32768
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

// pooledFilter 定义支持直接输出池化表面的内置滤镜内部接口
type pooledFilter interface {
	applyPooled(ctx context.Context, src *Surface) (*Surface, error)
}

// blurBoxPass 描述单趟一维盒式模糊的左右半宽
type blurBoxPass struct {
	left  int
	right int
}

// filterScratch 封装滤镜执行期间可复用的2块字节临时缓冲与行累加器、uint16距离场工作切片
type filterScratch struct {
	buf0   []byte
	buf1   []byte
	acc    []uint32
	dist16 []uint16
	distSq []int64
	edtV   []int
	edtZ   []float64
	edtF   []float64
}

// init 预计算ColorMatrixFilter反预乘所需的256级Alpha倒数查找表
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
	total := int64(cap(sc.buf0)) + int64(cap(sc.buf1)) + int64(cap(sc.acc))*4 + int64(cap(sc.dist16))*2 + int64(cap(sc.distSq))*8 + int64(cap(sc.edtV))*8 + int64(cap(sc.edtZ))*8 + int64(cap(sc.edtF))*8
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

// boxDivMul32 计算32位SIMD无误差定点除法乘子，仅在2<=win<=4095区间启用
// 入参: win 窗口宽度
// 返回: uint32 32位定点倒数乘子
func boxDivMul32(win int) uint32 {
	if win >= 2 && win <= 4095 {
		return uint32(((uint64(1) << 32) + uint64(win) - 1) / uint64(win))
	}
	return 0
}

// filterParallelStripes 将一维区间按align对齐均匀切分并在多核Goroutine上并发执行
// 入参: ctx 取消Context, total 总长度, align 切分对齐粒度, minChunk 单核最小任务量, fn 区间处理回调
// 返回: error 首个执行或取消错误
func filterParallelStripes(ctx context.Context, total, align, minChunk int, fn func(start, end int) error) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	workers := min(runtime.GOMAXPROCS(0), total/minChunk)
	if workers <= 1 {
		return fn(0, total)
	}
	units := (total + align - 1) / align
	step := ((units + workers - 1) / workers) * align
	firstEnd := min(step, total)
	if firstEnd >= total {
		return fn(0, total)
	}
	var wg sync.WaitGroup
	var errMu sync.Mutex
	var firstErr error
	recordErr := func(err error) {
		if err == nil {
			return
		}
		errMu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		errMu.Unlock()
	}
	for s := firstEnd; s < total; s += step {
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				recordErr(err)
				break
			}
		}
		start := s
		end := min(start+step, total)
		wg.Add(1)
		go func() {
			defer wg.Done()
			if ctx != nil {
				if err := ctx.Err(); err != nil {
					recordErr(err)
					return
				}
			}
			if err := fn(start, end); err != nil {
				recordErr(err)
			}
		}()
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			recordErr(err)
		} else if err := fn(0, firstEnd); err != nil {
			recordErr(err)
		}
	} else if err := fn(0, firstEnd); err != nil {
		recordErr(err)
	}
	wg.Wait()
	return firstErr
}

// buildColorMatrixKernel 预打包ColorMatrixFilter的列向量矩阵与透明像素常量
// 入参: m 5x4行主序色彩矩阵
// 返回: colorMatrixKernel SIMD列向量矩阵核
func buildColorMatrixKernel(m [20]float64) colorMatrixKernel {
	const inv255 = 1.0 / 255.0
	var km colorMatrixKernel
	km.col0 = [4]float64{m[0], m[5], m[10], m[15]}
	km.col1 = [4]float64{m[1], m[6], m[11], m[16]}
	km.col2 = [4]float64{m[2], m[7], m[12], m[17]}
	km.col3 = [4]float64{m[3], m[8], m[13], m[18]}
	km.col4 = [4]float64{m[4], m[9], m[14], m[19]}
	km.col0s = [4]float64{m[0] * inv255, m[5] * inv255, m[10] * inv255, m[15] * inv255}
	km.col1s = [4]float64{m[1] * inv255, m[6] * inv255, m[11] * inv255, m[16] * inv255}
	km.col2s = [4]float64{m[2] * inv255, m[7] * inv255, m[12] * inv255, m[17] * inv255}
	km.off1 = [4]float64{m[3] + m[4], m[8] + m[9], m[13] + m[14], m[18] + m[19]}
	if m[19] > 0 {
		za := clampUnit64(m[19])
		zr := clampUnit64(m[4]) * za
		zg := clampUnit64(m[9]) * za
		zb := clampUnit64(m[14]) * za
		km.zeroPx = uint32(uint8(zr*255.0+0.5)) | uint32(uint8(zg*255.0+0.5))<<8 | uint32(uint8(zb*255.0+0.5))<<16 | uint32(uint8(za*255.0+0.5))<<24
	}
	return km
}

// boxBlurHRGBA 对预乘RGBA8缓冲执行单趟水平一维滑动窗口盒式模糊（越界边缘复制）
// 入参: ctx 取消Context, src 源字节切片, srcStride 源行跨度, dst 目标字节切片, dstStride 目标行跨度, w 宽度, h 高度, p 盒滤参数
// 返回: error 取消错误
func boxBlurHRGBA(ctx context.Context, src []byte, srcStride int, dst []byte, dstStride, w, h int, p blurBoxPass) error {
	left, right := p.left, p.right
	win := uint32(left + right + 1)
	half := win >> 1
	mul32 := boxDivMul32(int(win))
	mul := boxDivMul(int(win))
	lastX := w - 1
	lastOff := lastX * 4
	fastSpan := w > left+right+1
	midEnd := w - 1 - right
	limit := min(right, lastX)
	extra := uint32(right - limit)
	runRows := func(y0, y1 int) error {
		m32 := uint64(mul32)
		for y := y0; y < y1; y++ {
			if (y-y0)&31 == 0 {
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
				if mul32 != 0 {
					acc := [4]uint32{sr, sg, sb, sa}
					if left > 0 {
						simdBoxBlurHRGBASpan(dRow[:left*4], sRow[(right+1)*4:], sRow[:4], &acc, left, 4, 0, half, mul32)
					}
					if midCount := midEnd - left; midCount > 0 {
						simdBoxBlurHRGBASpan(dRow[left*4:], sRow[(left+right+1)*4:], sRow, &acc, midCount, 4, 4, half, mul32)
					}
					if rightCount := lastX - midEnd; rightCount > 0 {
						simdBoxBlurHRGBASpan(dRow[midEnd*4:], sRow[lastOff:], sRow[(midEnd-left)*4:], &acc, rightCount, 0, 4, half, mul32)
					}
					px := uint32((uint64(acc[0]+half)*m32)>>32) | uint32((uint64(acc[1]+half)*m32)>>32)<<8 | uint32((uint64(acc[2]+half)*m32)>>32)<<16 | uint32((uint64(acc[3]+half)*m32)>>32)<<24
					binary.LittleEndian.PutUint32(dRow[lastOff:], px)
					continue
				}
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
	if w*h >= filterParallelMinPixels && h >= 32 {
		return filterParallelStripes(ctx, h, 1, 16, runRows)
	}
	return runRows(0, h)
}

// boxBlurVRGBA 使用行连续扫描与可复用累加器对预乘RGBA8缓冲执行单趟垂直盒式模糊（越界边缘复制）
// 入参: ctx 取消Context, src 源字节切片, srcStride 源行跨度, dst 目标字节切片, dstStride 目标行跨度, w 宽度, h 高度, p 盒滤参数, acc 行累加器
// 返回: error 取消错误
func boxBlurVRGBA(ctx context.Context, src []byte, srcStride int, dst []byte, dstStride, w, h int, p blurBoxPass, acc []uint32) error {
	left, right := p.left, p.right
	win := uint32(left + right + 1)
	half := win >> 1
	mul32 := boxDivMul32(int(win))
	mul := boxDivMul(int(win))
	rowBytes := w * 4
	acc = acc[:rowBytes]
	lastY := h - 1
	factor := uint32(left + 1)
	limit := min(right, lastY)
	extra := right - limit
	runCols := func(c0, c1 int) error {
		subAcc := acc[c0:c1]
		n := c1 - c0
		s0 := src[c0:c1]
		for i := range n {
			subAcc[i] = uint32(s0[i]) * factor
		}
		for k := 1; k <= limit; k++ {
			simdBoxBlurVAccAdd(subAcc, src[k*srcStride+c0:k*srcStride+c1])
		}
		if extra > 0 {
			sLast := src[lastY*srcStride+c0 : lastY*srcStride+c1]
			ex := uint32(extra)
			for i := range n {
				subAcc[i] += uint32(sLast[i]) * ex
			}
		}
		if mul32 != 0 {
			for y := range h {
				if y&31 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				dRow := dst[y*dstStride+c0 : y*dstStride+c1]
				if y == lastY {
					simdBoxBlurVWrite(dRow, subAcc, half, mul32)
					break
				}
				sy := min(max(y-left, 0), lastY)
				ay := min(max(y+right+1, 0), lastY)
				if sy != ay {
					simdBoxBlurVStep(dRow, src[ay*srcStride+c0:ay*srcStride+c1], src[sy*srcStride+c0:sy*srcStride+c1], subAcc, half, mul32)
				} else {
					simdBoxBlurVWrite(dRow, subAcc, half, mul32)
				}
			}
			return nil
		}
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			dRow := dst[y*dstStride+c0 : y*dstStride+c1]
			if mul != 0 {
				for i := range n {
					dRow[i] = uint8((uint64(subAcc[i]+half) * mul) >> 40)
				}
			} else {
				for i := range n {
					dRow[i] = uint8((subAcc[i] + half) / win)
				}
			}
			if y == lastY {
				break
			}
			sy := min(max(y-left, 0), lastY)
			ay := min(max(y+right+1, 0), lastY)
			if sy != ay {
				sSub := src[sy*srcStride+c0 : sy*srcStride+c1]
				sAdd := src[ay*srcStride+c0 : ay*srcStride+c1]
				for i := range n {
					subAcc[i] += uint32(sAdd[i]) - uint32(sSub[i])
				}
			}
		}
		return nil
	}
	if w*h >= filterParallelMinPixels && rowBytes >= 256 {
		return filterParallelStripes(ctx, rowBytes, 64, 128, runCols)
	}
	return runCols(0, rowBytes)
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
	mul32 := boxDivMul32(int(win))
	mul := boxDivMul(int(win))
	lastX := w - 1
	fastSpan := w > left+right+1
	midEnd := w - 1 - right
	limit := min(right, lastX)
	runRows := func(y0, y1 int) error {
		m32 := uint64(mul32)
		y := y0
		if fastSpan && mul32 != 0 {
			for ; y+4 <= y1; y += 4 {
				if (y-y0)&31 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				s0 := src[y*w : (y+1)*w]
				s1 := src[(y+1)*w : (y+2)*w]
				s2 := src[(y+2)*w : (y+3)*w]
				s3 := src[(y+3)*w : (y+4)*w]
				d0 := dst[y*w : (y+1)*w]
				d1 := dst[(y+1)*w : (y+2)*w]
				d2 := dst[(y+2)*w : (y+3)*w]
				d3 := dst[(y+3)*w : (y+4)*w]
				var sums [4]uint32
				for k := 0; k <= limit; k++ {
					sums[0] += uint32(s0[k])
					sums[1] += uint32(s1[k])
					sums[2] += uint32(s2[k])
					sums[3] += uint32(s3[k])
				}
				if left > 0 {
					simdBoxBlurHAlpha4Rows(d0, d1, d2, d3, s0[right+1:], s1[right+1:], s2[right+1:], s3[right+1:], nil, nil, nil, nil, &sums, left, 1, 0, half, mul32)
				}
				if midCount := midEnd - left; midCount > 0 {
					simdBoxBlurHAlpha4Rows(d0[left:], d1[left:], d2[left:], d3[left:], s0[left+right+1:], s1[left+right+1:], s2[left+right+1:], s3[left+right+1:], s0, s1, s2, s3, &sums, midCount, 1, 1, half, mul32)
				}
				if rightCount := lastX - midEnd; rightCount > 0 {
					simdBoxBlurHAlpha4Rows(d0[midEnd:], d1[midEnd:], d2[midEnd:], d3[midEnd:], nil, nil, nil, nil, s0[midEnd-left:], s1[midEnd-left:], s2[midEnd-left:], s3[midEnd-left:], &sums, rightCount, 0, 1, half, mul32)
				}
				d0[lastX] = uint8((uint64(sums[0]+half) * m32) >> 32)
				d1[lastX] = uint8((uint64(sums[1]+half) * m32) >> 32)
				d2[lastX] = uint8((uint64(sums[2]+half) * m32) >> 32)
				d3[lastX] = uint8((uint64(sums[3]+half) * m32) >> 32)
			}
		}
		for ; y < y1; y++ {
			if (y-y0)&31 == 0 {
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
	if w*h >= filterParallelMinPixels && h >= 32 {
		return filterParallelStripes(ctx, h, 4, 16, runRows)
	}
	return runRows(0, h)
}

// boxBlurVAlpha 使用行连续扫描与可复用累加器对单通道Alpha8缓冲执行单趟垂直盒式模糊（越界补零）
// 入参: ctx 取消Context, src 源Alpha切片, dst 目标Alpha切片, w 宽度, h 高度, p 盒滤参数, acc 行累加器
// 返回: error 取消错误
func boxBlurVAlpha(ctx context.Context, src, dst []byte, w, h int, p blurBoxPass, acc []uint32) error {
	left, right := p.left, p.right
	win := uint32(left + right + 1)
	half := win >> 1
	mul32 := boxDivMul32(int(win))
	mul := boxDivMul(int(win))
	acc = acc[:w]
	lastY := h - 1
	limit := min(right, lastY)
	runCols := func(c0, c1 int) error {
		subAcc := acc[c0:c1]
		n := c1 - c0
		clear(subAcc)
		for k := 0; k <= limit; k++ {
			simdBoxBlurVAccAdd(subAcc, src[k*w+c0:k*w+c1])
		}
		if mul32 != 0 {
			for y := range h {
				if y&31 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				dRow := dst[y*w+c0 : y*w+c1]
				if y == lastY {
					simdBoxBlurVWrite(dRow, subAcc, half, mul32)
					break
				}
				subY := y - left
				addY := y + right + 1
				hasSub := subY >= 0
				hasAdd := addY < h
				if hasSub && hasAdd {
					simdBoxBlurVStep(dRow, src[addY*w+c0:addY*w+c1], src[subY*w+c0:subY*w+c1], subAcc, half, mul32)
				} else {
					simdBoxBlurVWrite(dRow, subAcc, half, mul32)
					if hasAdd {
						simdBoxBlurVAccAdd(subAcc, src[addY*w+c0:addY*w+c1])
					} else if hasSub {
						simdBoxBlurVAccSub(subAcc, src[subY*w+c0:subY*w+c1])
					}
				}
			}
			return nil
		}
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			dRow := dst[y*w+c0 : y*w+c1]
			if mul != 0 {
				for i := range n {
					dRow[i] = uint8((uint64(subAcc[i]+half) * mul) >> 40)
				}
			} else {
				for i := range n {
					dRow[i] = uint8((subAcc[i] + half) / win)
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
				sSub := src[subY*w+c0 : subY*w+c1]
				sAdd := src[addY*w+c0 : addY*w+c1]
				for i := range n {
					subAcc[i] += uint32(sAdd[i]) - uint32(sSub[i])
				}
			} else if hasAdd {
				sAdd := src[addY*w+c0 : addY*w+c1]
				for i := range n {
					subAcc[i] += uint32(sAdd[i])
				}
			} else if hasSub {
				sSub := src[subY*w+c0 : subY*w+c1]
				for i := range n {
					subAcc[i] -= uint32(sSub[i])
				}
			}
		}
		return nil
	}
	if w*h >= filterParallelMinPixels && w >= 256 {
		return filterParallelStripes(ctx, w, 64, 128, runCols)
	}
	return runCols(0, w)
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
		runRows := func(y0, y1 int) error {
			for y := y0; y < y1; y++ {
				if (y-y0)&63 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				simdExtractAlphaRGBA8(dst[y*w:y*w+w], src[y*srcStride:y*srcStride+w*4], w)
			}
			return nil
		}
		if w*h >= filterParallelMinPixels && h >= 32 {
			return filterParallelStripes(ctx, h, 1, 16, runRows)
		}
		return runRows(0, h)
	}
	if dx == math.Trunc(dx) && dy == math.Trunc(dy) {
		ix, iy := int(dx), int(dy)
		xStart := max(0, ix)
		xEnd := min(w, w+ix)
		runRows := func(y0, y1 int) error {
			for y := y0; y < y1; y++ {
				if (y-y0)&63 == 0 {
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
				sRow := src[sy*srcStride : sy*srcStride+w*4]
				simdExtractAlphaRGBA8(dRow[xStart:xEnd], sRow[(xStart-ix)*4:(xEnd-ix)*4], xEnd-xStart)
			}
			return nil
		}
		if w*h >= filterParallelMinPixels && h >= 32 {
			return filterParallelStripes(ctx, h, 1, 16, runRows)
		}
		return runRows(0, h)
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
	runRows := func(y0, y1 int) error {
		for y := y0; y < y1; y++ {
			if (y-y0)&31 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			dRow := dst[y*w : y*w+w]
			sy0 := y + oy
			sy1 := sy0 + 1
			var r0, r1 []byte
			if sy0 >= 0 && sy0 < h {
				r0 = src[sy0*srcStride : sy0*srcStride+w*4]
			}
			if sy1 >= 0 && sy1 < h {
				r1 = src[sy1*srcStride : sy1*srcStride+w*4]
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
					simdExtractBilinearAlphaRGBA8(dMid, r0[sStart:sEnd], r1[sStart:sEnd], safeEnd-safeStart, w00, w10, w01, w11)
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
	if w*h >= filterParallelMinPixels && h >= 32 {
		return filterParallelStripes(ctx, h, 1, 16, runRows)
	}
	return runRows(0, h)
}

// composeShadowOverRGBA8 将着色后的投影或外发光层与源预乘RGBA8按SrcOver合成（或仅输出阴影/光晕）
// 入参: ctx 取消Context, src 源RGBA8字节切片, srcStride 源行跨度, maskAlpha 模糊后的单通道Alpha切片, dst 目标RGBA8字节切片, dstStride 目标行跨度, w 宽度, h 高度, lut 256级打包预乘查找表, effectOnly 是否仅输出阴影或光晕
// 返回: error 取消错误
func composeShadowOverRGBA8(ctx context.Context, src []byte, srcStride int, maskAlpha, dst []byte, dstStride, w, h int, lut *[256]uint32, effectOnly bool) error {
	runRows := func(y0, y1 int) error {
		for y := y0; y < y1; y++ {
			if (y-y0)&31 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			mRow := maskAlpha[y*w : y*w+w]
			dRow := dst[y*dstStride : y*dstStride+w*4]
			if effectOnly {
				x := 0
				for ; x+4 <= w; x += 4 {
					o := x * 4
					binary.LittleEndian.PutUint32(dRow[o:], lut[mRow[x]])
					binary.LittleEndian.PutUint32(dRow[o+4:], lut[mRow[x+1]])
					binary.LittleEndian.PutUint32(dRow[o+8:], lut[mRow[x+2]])
					binary.LittleEndian.PutUint32(dRow[o+12:], lut[mRow[x+3]])
				}
				for ; x < w; x++ {
					binary.LittleEndian.PutUint32(dRow[x*4:], lut[mRow[x]])
				}
				continue
			}
			sRow := src[y*srcStride : y*srcStride+w*4]
			simdComposeShadowOverRGBA8(dRow, sRow, mRow, lut, w)
		}
		return nil
	}
	if w*h >= filterParallelMinPixels && h >= 32 {
		return filterParallelStripes(ctx, h, 1, 16, runRows)
	}
	return runRows(0, h)
}

// composeInnerShadowRGBA8 将反相模糊后的内阴影按SrcAtop经SIMD内核精确合成到源预乘RGBA8像素内部
// 入参: ctx 取消Context, src 源RGBA8字节切片, srcStride 源行跨度, blurAlpha 偏移模糊后的源Alpha切片, dst 目标RGBA8字节切片, dstStride 目标行跨度, w 宽度, h 高度, lut 256级打包预乘查找表
// 返回: error 取消错误
func composeInnerShadowRGBA8(ctx context.Context, src []byte, srcStride int, blurAlpha, dst []byte, dstStride, w, h int, lut *[256]uint32) error {
	runRows := func(y0, y1 int) error {
		for y := y0; y < y1; y++ {
			if (y-y0)&31 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			sRow := src[y*srcStride : y*srcStride+w*4]
			bRow := blurAlpha[y*w : y*w+w]
			dRow := dst[y*dstStride : y*dstStride+w*4]
			simdComposeInnerShadowRGBA8(dRow, sRow, bRow, lut, w)
		}
		return nil
	}
	if w*h >= filterParallelMinPixels && h >= 32 {
		return filterParallelStripes(ctx, h, 1, 16, runRows)
	}
	return runRows(0, h)
}

// applySoftEdgeRGBA8 通过uint16垂直距离缓冲与多核并行Felzenszwalb-Huttenlocher精确二维欧氏抛物线包络对预乘RGBA8执行Alpha边缘腐蚀羽化
// 入参: ctx 取消Context, src 源RGBA8字节切片, srcStride 源行跨度, dst 目标RGBA8字节切片, dstStride 目标行跨度, w 宽度, h 高度, radius 柔边羽化半径, sc 临时工作缓冲
// 返回: error 取消错误
func applySoftEdgeRGBA8(ctx context.Context, src []byte, srcStride int, dst []byte, dstStride, w, h int, radius float64, sc *filterScratch) error {
	maxDim := max(w, h) + 1
	limit := maxDim
	if c := math.Ceil(radius) + 2; c < float64(maxDim) {
		limit = int(c)
	}
	invRad := 1.0 / radius
	maxD := radius + 0.5
	maxDSq := maxD * maxD
	var scaleLUT [4097]uint8
	useLUT := maxDSq <= 4096
	lutLim := 0
	if useLUT {
		lutLim = min(4096, int(math.Ceil(maxDSq)))
		for d2 := 1; d2 <= lutLim; d2++ {
			scaleLUT[d2] = clampByte((math.Sqrt(float64(d2)) - 0.5) * invRad * 255.0)
		}
	}
	if limit <= math.MaxUint16 {
		lim16 := uint16(limit)
		dist16 := ensureSlice(&sc.dist16, w*h)
		sRow0 := src[:w*4]
		dRow0 := dist16[:w]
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
			prevRow := dist16[(y-1)*w : y*w]
			dRow := dist16[y*w : y*w+w]
			for x := range w {
				if sRow[x*4+3] == 0 {
					dRow[x] = 0
					continue
				}
				d := prevRow[x]
				if d < lim16 {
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
			dRow := dist16[y*w : y*w+w]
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
				if uint16(d) < dRow[x] {
					dRow[x] = uint16(d)
				}
			}
		}
		n := w + 2
		runRows := func(y0, y1 int) error {
			var v []int
			var z, f []float64
			if y0 == 0 && y1 == h {
				v = ensureSlice(&sc.edtV, n)
				z = ensureSlice(&sc.edtZ, n+1)
				f = ensureSlice(&sc.edtF, n)
			} else {
				v = make([]int, n)
				z = make([]float64, n+1)
				f = make([]float64, n)
			}
			for y := y0; y < y1; y++ {
				if (y-y0)&31 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				dRow := dist16[y*w : y*w+w]
				f[0] = 0
				for x := range w {
					dv := uint32(dRow[x])
					f[x+1] = float64(dv * dv)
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
					var scale uint32
					if useLUT {
						scale = uint32(scaleLUT[int(d2)])
					} else {
						scale = uint32(clampByte((math.Sqrt(d2) - 0.5) * invRad * 255.0))
					}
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
		if w*h >= filterParallelMinPixels && h >= 32 && dstStride >= w*4 {
			return filterParallelStripes(ctx, h, 1, 16, runRows)
		}
		return runRows(0, h)
	}
	limit64 := int64(limit)
	limitSq := int64(math.MaxInt64 / 2)
	if limit64 <= 0 {
		limitSq = 0
	} else if limit64 <= math.MaxInt64/limit64 {
		limitSq = limit64 * limit64
	}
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
			if d < limit64 {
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
			cur := dRow[x]
			if int64(d) < cur {
				cur = int64(d)
			}
			if cur >= limit64 {
				dRow[x] = limitSq
			} else if cur > 0 && cur > math.MaxInt64/cur {
				dRow[x] = limitSq
			} else {
				dRow[x] = cur * cur
			}
		}
	}
	n := w + 2
	runRows64 := func(y0, y1 int) error {
		var v []int
		var z, f []float64
		if y0 == 0 && y1 == h {
			v = ensureSlice(&sc.edtV, n)
			z = ensureSlice(&sc.edtZ, n+1)
			f = ensureSlice(&sc.edtF, n)
		} else {
			v = make([]int, n)
			z = make([]float64, n+1)
			f = make([]float64, n)
		}
		for y := y0; y < y1; y++ {
			if (y-y0)&31 == 0 {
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
	if w*h >= filterParallelMinPixels && h >= 32 && dstStride >= w*4 {
		return filterParallelStripes(ctx, h, 1, 16, runRows64)
	}
	return runRows64(0, h)
}

// applyRGBA8FilterBridge 统一包装RGBA8快路径与任意非RGBA8像素格式的通用滤镜桥接
// 入参: ctx 取消Context, src 源像素表面, pooled 是否从分档池分配输出表面, fn 核心RGBA8滤镜处理回调
// 返回: *Surface 滤镜结果表面, error 参数或取消错误
func applyRGBA8FilterBridge(ctx context.Context, src *Surface, pooled bool, fn func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error) (*Surface, error) {
	if !src.valid() {
		return nil, ErrInvalid
	}
	ctx = filterContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var (
		dst *Surface
		err error
	)
	if pooled {
		dst, err = acquireSurfaceRaw(src.Width, src.Height, src.Format, src.Space)
	} else {
		dst, err = NewSurface(src.Width, src.Height, src.Format, src.Space)
	}
	if err != nil {
		return nil, err
	}
	if pooled && dst.Format == PixelGray1 {
		clear(dst.Data)
	}
	sc := acquireFilterScratch()
	defer releaseFilterScratch(sc)
	if src.Format == PixelRGBA8Premul {
		if err := fn(ctx, src.Data, src.Stride, dst.Data, dst.Stride, src.Width, src.Height, sc); err != nil {
			if pooled {
				dst.Release()
			}
			return nil, err
		}
		return dst, nil
	}
	srcRGBA, err := unpackSurfaceRGBA8(ctx, src)
	if err != nil {
		if pooled {
			dst.Release()
		}
		return nil, err
	}
	dstRGBA := make([]byte, src.Width*src.Height*4)
	if err := fn(ctx, srcRGBA, src.Width*4, dstRGBA, src.Width*4, src.Width, src.Height, sc); err != nil {
		if pooled {
			dst.Release()
		}
		return nil, err
	}
	if err := packRGBA8ToSurface(ctx, dst, dstRGBA); err != nil {
		if pooled {
			dst.Release()
		}
		return nil, err
	}
	return dst, nil
}

// applyColorMatrixInternal 统一执行ColorMatrixFilter的池化或独立表面色彩矩阵变换
// 入参: ctx 取消Context, src 输入像素表面, m 5x4色彩矩阵, pooled 是否从分档池分配输出表面
// 返回: *Surface 色彩变换结果表面, error 参数或取消错误
func applyColorMatrixInternal(ctx context.Context, src *Surface, m [20]float64, pooled bool) (*Surface, error) {
	if !src.valid() {
		return nil, ErrInvalid
	}
	ctx = filterContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var (
		dst *Surface
		err error
	)
	if pooled {
		dst, err = acquireSurfaceRaw(src.Width, src.Height, src.Format, src.Space)
	} else {
		dst, err = NewSurface(src.Width, src.Height, src.Format, src.Space)
	}
	if err != nil {
		return nil, err
	}
	if pooled && dst.Format == PixelGray1 {
		clear(dst.Data)
	}
	w, h := src.Width, src.Height
	if src.Format == PixelRGBA8Premul {
		km := buildColorMatrixKernel(m)
		runRows := func(y0, y1 int) error {
			for y := y0; y < y1; y++ {
				if (y-y0)&31 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				sRow := src.Data[y*src.Stride : y*src.Stride+w*4]
				dRow := dst.Data[y*dst.Stride : y*dst.Stride+w*4]
				simdColorMatrixRGBA8Row(dRow, sRow, w, &km, &filterInvAlphaLUT)
			}
			return nil
		}
		if w*h >= filterColorMatrixMinPixels && h >= 16 {
			err = filterParallelStripes(ctx, h, 1, 8, runRows)
		} else {
			err = runRows(0, h)
		}
		if err != nil {
			if pooled {
				dst.Release()
			}
			return nil, err
		}
		return dst, nil
	}
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				if pooled {
					dst.Release()
				}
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
	return applyRGBA8FilterBridge(ctx, src, false, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
		return boxBlur3PassRGBA(ctx, srcRGBA, srcStride, dstRGBA, dstStride, w, h, passes, sc)
	})
}

// applyPooled 对输入表面执行三趟盒式高斯模糊并返回可归还池化表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 池化模糊结果表面, error 参数或取消错误
func (f BlurFilter) applyPooled(ctx context.Context, src *Surface) (*Surface, error) {
	passes, _ := blurBoxPasses(f.Radius)
	return applyRGBA8FilterBridge(ctx, src, true, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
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
	return applyRGBA8FilterBridge(ctx, src, false, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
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

// applyPooled 对输入表面生成投影滤镜结果并返回可归还池化表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 池化投影结果表面, error 参数或取消错误
func (f DropShadowFilter) applyPooled(ctx context.Context, src *Surface) (*Surface, error) {
	passes, _ := blurBoxPasses(f.Radius)
	dx, dy := sanitizeFiniteFloat(f.DX), sanitizeFiniteFloat(f.DY)
	lut := buildTintPremulLUT(f.Color)
	return applyRGBA8FilterBridge(ctx, src, true, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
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
	return applyRGBA8FilterBridge(ctx, src, false, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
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

// applyPooled 对输入表面计算内阴影滤镜结果并返回可归还池化表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 池化内阴影结果表面, error 参数或取消错误
func (f InnerShadowFilter) applyPooled(ctx context.Context, src *Surface) (*Surface, error) {
	passes, _ := blurBoxPasses(f.Radius)
	dx, dy := sanitizeFiniteFloat(f.DX), sanitizeFiniteFloat(f.DY)
	lut := buildTintPremulLUT(f.Color)
	return applyRGBA8FilterBridge(ctx, src, true, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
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
	return applyRGBA8FilterBridge(ctx, src, false, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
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

// applyPooled 对输入表面生成外发光滤镜结果并返回可归还池化表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 池化外发光结果表面, error 参数或取消错误
func (f GlowFilter) applyPooled(ctx context.Context, src *Surface) (*Surface, error) {
	passes, _ := blurBoxPasses(f.Radius)
	lut := buildTintPremulLUT(f.Color)
	return applyRGBA8FilterBridge(ctx, src, true, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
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
	return applyRGBA8FilterBridge(ctx, src, false, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
		if !(f.Radius > 0) || f.Radius-f.Radius != 0 {
			copyRGBA8Rows(dstRGBA, dstStride, srcRGBA, srcStride, w, h)
			return nil
		}
		return applySoftEdgeRGBA8(ctx, srcRGBA, srcStride, dstRGBA, dstStride, w, h, f.Radius, sc)
	})
}

// applyPooled 对输入表面执行柔边羽化并返回可归还池化表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 池化柔边结果表面, error 参数或取消错误
func (f SoftEdgeFilter) applyPooled(ctx context.Context, src *Surface) (*Surface, error) {
	return applyRGBA8FilterBridge(ctx, src, true, func(ctx context.Context, srcRGBA []byte, srcStride int, dstRGBA []byte, dstStride, w, h int, sc *filterScratch) error {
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
	return applyColorMatrixInternal(ctx, src, f.Matrix, false)
}

// applyPooled 对输入表面应用5x4色彩矩阵并返回可归还池化表面
// 入参: ctx 取消Context, src 输入像素表面
// 返回: *Surface 池化色彩变换结果表面, error 参数或取消错误
func (f ColorMatrixFilter) applyPooled(ctx context.Context, src *Surface) (*Surface, error) {
	return applyColorMatrixInternal(ctx, src, f.Matrix, true)
}
