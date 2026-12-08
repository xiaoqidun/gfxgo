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
	"encoding/binary"
	"image"
	"math"
	"sort"
	"sync"
)

// FilterMode 定义图像纹理重采样插值模式
type FilterMode uint8

// 图像重采样模式枚举
const (
	FilterAuto FilterMode = iota
	FilterNearest
	FilterBilinear
	FilterBicubic
)

// axisTap 保存可分离一维重采样的单个源像素索引与核权重
type axisTap struct {
	idx int
	w   float32
}

// axisPlan 保存目标轴上各像素对应的一维采样权重表与涉及的源坐标范围
type axisPlan struct {
	dst    []int
	tapOff []int
	tapLen []int
	taps   []axisTap
	minSrc int
	maxSrc int
}

// compiledImagePlan 保存帧级预编译的轴对齐图像重采样计划，供全帧所有瓦片只读切片共享
type compiledImagePlan struct {
	axis0   bool
	axis90  bool
	boxArea bool
	filter  FilterMode
	copy11  bool
	offX    int
	offY    int
	xPlan   axisPlan
	yPlan   axisPlan
}

// imageTileScratch 复用轴对齐可分离重采样的环形行缓存与一维采样计划
type imageTileScratch struct {
	xPlan     axisPlan
	yPlan     axisPlan
	horiz     []Color
	horizRGB  [][3]float32
	maskHoriz []float32
	slotTag   []int
	srcOffs   []int
}

// imageTileScratchPool 复用瓦片级图像缩放临时缓冲，消除多核贴图渲染高频堆分配
var imageTileScratchPool = sync.Pool{
	New: func() any {
		return &imageTileScratch{}
	},
}

// releaseImageTileScratch 按容量上限截断超大行缓存后归还瓦片图像重采样缓冲
// 入参: sc 待归还的瓦片重采样缓冲
func releaseImageTileScratch(sc *imageTileScratch) {
	if cap(sc.horiz) > 1<<18 {
		sc.horiz = nil
	}
	if cap(sc.horizRGB) > 1<<18 {
		sc.horizRGB = nil
	}
	if cap(sc.maskHoriz) > 1<<19 {
		sc.maskHoriz = nil
	}
	if cap(sc.srcOffs) > 1<<18 {
		sc.srcOffs = nil
	}
	imageTileScratchPool.Put(sc)
}

// maxSrcSpan 返回采样计划中单个输出像素所需源坐标的最大跨度
// 返回: int 最大源坐标跨度（至少为1）
func (p *axisPlan) maxSrcSpan() int {
	maxSpan := 1
	for i := range p.dst {
		off := p.tapOff[i]
		n := p.tapLen[i]
		if n <= 1 {
			continue
		}
		lo, hi := p.taps[off].idx, p.taps[off].idx
		for ti := off + 1; ti < off+n; ti++ {
			idx := p.taps[ti].idx
			if idx < lo {
				lo = idx
			}
			if idx > hi {
				hi = idx
			}
		}
		if span := hi - lo + 1; span > maxSpan {
			maxSpan = span
		}
	}
	return maxSpan
}

// prepareRingSlots 为环形缓存准备指定槽位数的标签切片并重置为未命中状态
// 入参: slots 环形槽位数
// 返回: []int 已初始化为-1的槽位标签切片
func (s *imageTileScratch) prepareRingSlots(slots int) []int {
	if cap(s.slotTag) < slots {
		s.slotTag = make([]int, slots)
	}
	tags := s.slotTag[:slots]
	for i := range tags {
		tags[i] = -1
	}
	return tags
}

// nextPow2 返回不小于n的最小2的幂，非正数返回1
// 入参: n 最小槽位数
// 返回: int 2的幂槽位数
func nextPow2(n int) int {
	if n <= 1 {
		return 1
	}
	p := 1
	for p < n {
		p <<= 1
	}
	return p
}

// compileAxisAlignedImagePlan 在帧级预编译轴对齐图像的全图采样计划与1:1对齐标记
// 入参: cmd 图像指令, region 帧渲染视口矩形
// 返回: *compiledImagePlan 预编译计划（非轴对齐或完全裁剪在外时返回nil）
func compileAxisAlignedImagePlan(cmd *compiledOp, region image.Rectangle) *compiledImagePlan {
	if !cmd.hasInv || cmd.surface == nil || !cmd.invMatrix.IsAffine() {
		return nil
	}
	inv := cmd.invMatrix
	axis0 := math.Abs(inv[1]) <= 1e-12 && math.Abs(inv[3]) <= 1e-12
	axis90 := !axis0 && math.Abs(inv[0]) <= 1e-12 && math.Abs(inv[4]) <= 1e-12
	if !axis0 && !axis90 {
		return nil
	}
	src := cmd.surface
	dstW, dstH := cmd.dstRect.Width(), cmd.dstRect.Height()
	if src.Width <= 0 || src.Height <= 0 || dstW <= 0 || dstH <= 0 {
		return nil
	}
	clipped := cmd.pxBounds.Intersect(region)
	if clipped.Empty() {
		return nil
	}
	sxToPix := float64(src.Width) / dstW
	syToPix := float64(src.Height) / dstH
	var scaleU, scaleV float64
	if axis0 {
		scaleU = math.Abs(inv[0]) * sxToPix
		scaleV = math.Abs(inv[4]) * syToPix
	} else {
		scaleU = math.Abs(inv[1]) * sxToPix
		scaleV = math.Abs(inv[3]) * syToPix
	}
	filter := cmd.filter
	boxArea := false
	if filter == FilterAuto {
		if scaleU > 1.5 || scaleV > 1.5 {
			boxArea = true
		} else {
			filter = FilterBilinear
		}
	}
	plan := &compiledImagePlan{
		axis0:   axis0,
		axis90:  axis90,
		boxArea: boxArea,
		filter:  filter,
	}
	if axis0 {
		buildAxisPlanInto(&plan.xPlan, clipped.Min.X, clipped.Max.X, cmd.dstRect.Min.X, dstW, src.Width, inv[0], inv[2], filter, boxArea, scaleU)
		if len(plan.xPlan.dst) == 0 {
			return nil
		}
		buildAxisPlanInto(&plan.yPlan, clipped.Min.Y, clipped.Max.Y, cmd.dstRect.Min.Y, dstH, src.Height, inv[4], inv[5], filter, boxArea, scaleV)
		if len(plan.yPlan.dst) == 0 {
			return nil
		}
		if !boxArea && inv[0] > 0 && inv[4] > 0 && math.Abs(inv[0]*sxToPix-1) <= 1e-9 && math.Abs(inv[4]*syToPix-1) <= 1e-9 {
			xd, yd := plan.xPlan.dst, plan.yPlan.dst
			nx, ny := len(xd), len(yd)
			if xd[nx-1]-xd[0]+1 == nx && yd[ny-1]-yd[0]+1 == ny {
				u0 := (inv[0]*(float64(xd[0])+0.5)+inv[2]-cmd.dstRect.Min.X)*sxToPix - 0.5
				offX := int(math.Round(u0)) - xd[0]
				uLast := (inv[0]*(float64(xd[nx-1])+0.5)+inv[2]-cmd.dstRect.Min.X)*sxToPix - 0.5
				v0 := (inv[4]*(float64(yd[0])+0.5)+inv[5]-cmd.dstRect.Min.Y)*syToPix - 0.5
				offY := int(math.Round(v0)) - yd[0]
				vLast := (inv[4]*(float64(yd[ny-1])+0.5)+inv[5]-cmd.dstRect.Min.Y)*syToPix - 0.5
				if math.Abs(u0-float64(xd[0]+offX)) <= 1e-6 && math.Abs(uLast-float64(xd[nx-1]+offX)) <= 1e-6 &&
					math.Abs(v0-float64(yd[0]+offY)) <= 1e-6 && math.Abs(vLast-float64(yd[ny-1]+offY)) <= 1e-6 &&
					xd[0]+offX >= 0 && xd[nx-1]+offX < src.Width && yd[0]+offY >= 0 && yd[ny-1]+offY < src.Height {
					plan.copy11 = true
					plan.offX = offX
					plan.offY = offY
				}
			}
		}
	} else {
		buildAxisPlanInto(&plan.yPlan, clipped.Min.Y, clipped.Max.Y, cmd.dstRect.Min.X, dstW, src.Width, inv[1], inv[2], filter, boxArea, scaleU)
		if len(plan.yPlan.dst) == 0 {
			return nil
		}
		buildAxisPlanInto(&plan.xPlan, clipped.Min.X, clipped.Max.X, cmd.dstRect.Min.Y, dstH, src.Height, inv[3], inv[5], filter, boxArea, scaleV)
		if len(plan.xPlan.dst) == 0 {
			return nil
		}
	}
	return plan
}

// sliceAxisPlan 在帧级采样计划上零分配截取指定瓦片区间[clipMin,clipMax)的子视图
// 入参: full 全图采样计划, clipMin 裁剪起点, clipMax 裁剪终点(不含)
// 返回: axisPlan 瓦片子视图, bool 是否存在有效输出像素
func sliceAxisPlan(full *axisPlan, clipMin, clipMax int) (axisPlan, bool) {
	dst := full.dst
	n := len(dst)
	if n == 0 || clipMin >= clipMax {
		return axisPlan{}, false
	}
	first, last := dst[0], dst[n-1]
	if clipMax <= first || clipMin > last {
		return axisPlan{}, false
	}
	var s, e int
	if last-first+1 == n {
		s = max(0, clipMin-first)
		e = min(n, clipMax-first)
	} else {
		s = sort.SearchInts(dst, clipMin)
		e = sort.SearchInts(dst, clipMax)
	}
	if s >= e {
		return axisPlan{}, false
	}
	sub := axisPlan{
		dst:    dst[s:e],
		tapOff: full.tapOff[s:e],
		tapLen: full.tapLen[s:e],
		taps:   full.taps,
	}
	lo, hi := sub.taps[sub.tapOff[0]].idx, sub.taps[sub.tapOff[0]].idx
	for _, pos := range [2]int{0, e - s - 1} {
		off := sub.tapOff[pos]
		end := off + sub.tapLen[pos]
		for ti := off; ti < end; ti++ {
			idx := sub.taps[ti].idx
			if idx < lo {
				lo = idx
			}
			if idx > hi {
				hi = idx
			}
		}
	}
	sub.minSrc = lo
	sub.maxSrc = hi
	return sub, true
}

// coversTile 判断帧级预编译图像计划是否严格覆盖指定瓦片的每一个像素
// 入参: tileRect 瓦片像素矩形
// 返回: bool 是否完整覆盖瓦片
func (p *compiledImagePlan) coversTile(tileRect image.Rectangle) bool {
	if p == nil || tileRect.Empty() {
		return false
	}
	xd, yd := p.xPlan.dst, p.yPlan.dst
	if len(xd) == 0 || len(yd) == 0 {
		return false
	}
	if xd[len(xd)-1]-xd[0]+1 != len(xd) || yd[len(yd)-1]-yd[0]+1 != len(yd) {
		return false
	}
	return xd[0] <= tileRect.Min.X && xd[len(xd)-1] >= tileRect.Max.X-1 && yd[0] <= tileRect.Min.Y && yd[len(yd)-1] >= tileRect.Max.Y-1
}

// sampleSurfacePremul 按指定重采样与延展模式在浮点图像坐标(u,v)处采样预乘颜色
// 入参: s 图像表面, u 源像素X坐标, v 源像素Y坐标, filter 重采样模式, spread 边缘延展模式, scaleX 水平降采步长, scaleY 垂直降采步长
// 返回: Color 预乘浮点颜色
func sampleSurfacePremul(s *Surface, u, v float64, filter FilterMode, spread SpreadMode, scaleX, scaleY float64) Color {
	if s == nil || s.Width <= 0 || s.Height <= 0 {
		return Transparent
	}
	if spread == SpreadNone && (u < 0 || v < 0 || u >= float64(s.Width) || v >= float64(s.Height)) {
		return Transparent
	}
	if s.Width == 1 && s.Height == 1 {
		return s.PixelPremulAt(0, 0)
	}
	if filter == FilterAuto {
		if scaleX > 1.5 || scaleY > 1.5 {
			return sampleBoxAreaPremul(s, u, v, scaleX, scaleY, spread)
		}
		filter = FilterBilinear
	}
	switch filter {
	case FilterNearest:
		ix, iy, ok := mapSampleCoord(int(math.Floor(u)), int(math.Floor(v)), s.Width, s.Height, spread)
		if !ok {
			return Transparent
		}
		return s.PixelPremulAt(ix, iy)
	case FilterBicubic:
		return sampleBicubicPremul(s, u-0.5, v-0.5, spread)
	default:
		if s.Format == PixelRGBA8Premul && spread == SpreadPad {
			return sampleRGBA8BilinearPad(s, u-0.5, v-0.5)
		}
		return sampleBilinearPremul(s, u-0.5, v-0.5, spread)
	}
}

// sampleRGBA8BilinearPad 对RGBA8预乘表面执行内联SpreadPad双线性采样，消除PixelPremulAt分派开销
// 入参: s RGBA8源表面, fx 像素中心X坐标, fy 像素中心Y坐标
// 返回: Color 预乘插值颜色
func sampleRGBA8BilinearPad(s *Surface, fx, fy float64) Color {
	x0 := int(math.Floor(fx))
	y0 := int(math.Floor(fy))
	tx := float32(fx - float64(x0))
	ty := float32(fy - float64(y0))
	wMax, hMax := s.Width-1, s.Height-1
	ix0 := min(max(x0, 0), wMax)
	ix1 := min(max(x0+1, 0), wMax)
	iy0 := min(max(y0, 0), hMax)
	iy1 := min(max(y0+1, 0), hMax)
	row0 := s.Data[iy0*s.Stride:]
	row1 := s.Data[iy1*s.Stride:]
	o0, o1 := ix0*4, ix1*4
	ux, uy := 1-tx, 1-ty
	w00, w10, w01, w11 := ux*uy, tx*uy, ux*ty, tx*ty
	const inv255 = float32(1.0 / 255.0)
	return Color{
		R: (float32(row0[o0])*w00 + float32(row0[o1])*w10 + float32(row1[o0])*w01 + float32(row1[o1])*w11) * inv255,
		G: (float32(row0[o0+1])*w00 + float32(row0[o1+1])*w10 + float32(row1[o0+1])*w01 + float32(row1[o1+1])*w11) * inv255,
		B: (float32(row0[o0+2])*w00 + float32(row0[o1+2])*w10 + float32(row1[o0+2])*w01 + float32(row1[o1+2])*w11) * inv255,
		A: (float32(row0[o0+3])*w00 + float32(row0[o1+3])*w10 + float32(row1[o0+3])*w01 + float32(row1[o1+3])*w11) * inv255,
	}
}

// sampleBilinearPremul 执行双线性预乘颜色插值
// 入参: s 源表面, fx 像素中心X坐标, fy 像素中心Y坐标, spread 延展模式
// 返回: Color 预乘插值颜色
func sampleBilinearPremul(s *Surface, fx, fy float64, spread SpreadMode) Color {
	x0 := int(math.Floor(fx))
	y0 := int(math.Floor(fy))
	tx := float32(fx - float64(x0))
	ty := float32(fy - float64(y0))
	c00 := fetchPixelSpread(s, x0, y0, spread)
	c10 := fetchPixelSpread(s, x0+1, y0, spread)
	c01 := fetchPixelSpread(s, x0, y0+1, spread)
	c11 := fetchPixelSpread(s, x0+1, y0+1, spread)
	ux, uy := 1-tx, 1-ty
	w00, w10, w01, w11 := ux*uy, tx*uy, ux*ty, tx*ty
	return Color{
		R: c00.R*w00 + c10.R*w10 + c01.R*w01 + c11.R*w11,
		G: c00.G*w00 + c10.G*w10 + c01.G*w01 + c11.G*w11,
		B: c00.B*w00 + c10.B*w10 + c01.B*w01 + c11.B*w11,
		A: c00.A*w00 + c10.A*w10 + c01.A*w01 + c11.A*w11,
	}
}

// sampleBicubicPremul 执行Catmull-Rom双三次预乘插值
// 入参: s 源表面, fx 像素中心X坐标, fy 像素中心Y坐标, spread 延展模式
// 返回: Color 预乘插值颜色
func sampleBicubicPremul(s *Surface, fx, fy float64, spread SpreadMode) Color {
	x0 := int(math.Floor(fx))
	y0 := int(math.Floor(fy))
	tx := fx - float64(x0)
	ty := fy - float64(y0)
	var wx, wy [4]float32
	for i := range 4 {
		wx[i] = float32(catmullRom(float64(i-1) - tx))
		wy[i] = float32(catmullRom(float64(i-1) - ty))
	}
	var out Color
	for j := range 4 {
		var row Color
		for i := range 4 {
			p := fetchPixelSpread(s, x0+i-1, y0+j-1, spread)
			w := wx[i]
			row.R += p.R * w
			row.G += p.G * w
			row.B += p.B * w
			row.A += p.A * w
		}
		w := wy[j]
		out.R += row.R * w
		out.G += row.G * w
		out.B += row.B * w
		out.A += row.A * w
	}
	out.A = clampUnit32(out.A)
	out.R = min(max(out.R, 0), out.A)
	out.G = min(max(out.G, 0), out.A)
	out.B = min(max(out.B, 0), out.A)
	return out
}

// sampleBoxAreaPremul 对高倍率缩小图像执行盒式区域平均降采样，有效抑制锯齿与摩尔纹
// 入参: s 源表面, u 中心X, v 中心Y, scaleX 水平覆盖宽度, scaleY 垂直覆盖高度, spread 延展模式
// 返回: Color 预乘区域均值颜色
func sampleBoxAreaPremul(s *Surface, u, v, scaleX, scaleY float64, spread SpreadMode) Color {
	hx := min(max(scaleX*0.5, 0.5), 16)
	hy := min(max(scaleY*0.5, 0.5), 16)
	if spread == SpreadRepeat {
		hx = min(hx, float64(s.Width)*0.5)
		hy = min(hy, float64(s.Height)*0.5)
	}
	x0, x1 := int(math.Floor(u-hx)), int(math.Floor(u+hx))
	y0, y1 := int(math.Floor(v-hy)), int(math.Floor(v+hy))
	if spread == SpreadRepeat {
		if x1-x0+1 > s.Width {
			x0, x1 = 0, s.Width-1
		}
		if y1-y0+1 > s.Height {
			y0, y1 = 0, s.Height-1
		}
	}
	stepX := max(1, (x1-x0+8)/8)
	stepY := max(1, (y1-y0+8)/8)
	if s.Format == PixelRGBA8Premul && spread == SpreadPad {
		var sr, sg, sb, sa uint32
		count := 0
		wMax, hMax := s.Width-1, s.Height-1
		for y := y0; y <= y1; y += stepY {
			iy := min(max(y, 0), hMax)
			row := s.Data[iy*s.Stride:]
			for x := x0; x <= x1; x += stepX {
				ix := min(max(x, 0), wMax)
				off := ix * 4
				sr += uint32(row[off])
				sg += uint32(row[off+1])
				sb += uint32(row[off+2])
				sa += uint32(row[off+3])
				count++
			}
		}
		if count == 0 {
			return Transparent
		}
		inv := float32(1.0 / (255.0 * float64(count)))
		return Color{R: float32(sr) * inv, G: float32(sg) * inv, B: float32(sb) * inv, A: float32(sa) * inv}
	}
	var sumR, sumG, sumB, sumA float32
	count := 0
	for y := y0; y <= y1; y += stepY {
		for x := x0; x <= x1; x += stepX {
			p := fetchPixelSpread(s, x, y, spread)
			sumR += p.R
			sumG += p.G
			sumB += p.B
			sumA += p.A
			count++
		}
	}
	if count == 0 {
		return Transparent
	}
	inv := 1.0 / float32(count)
	return Color{R: sumR * inv, G: sumG * inv, B: sumB * inv, A: sumA * inv}
}

// fetchPixelSpread 按延展模式读取整数坐标处预乘像素
// 入参: s 源表面, x 整数X, y 整数Y, spread 延展模式
// 返回: Color 预乘像素
func fetchPixelSpread(s *Surface, x, y int, spread SpreadMode) Color {
	ix, iy, ok := mapSampleCoord(x, y, s.Width, s.Height, spread)
	if !ok {
		return Transparent
	}
	return s.PixelPremulAt(ix, iy)
}

// mapSampleCoord 按延展策略将整数坐标映射至合法像素索引
// 入参: x 横坐标, y 纵坐标, w 宽度, h 高度, spread 延展模式
// 返回: int 映射X, int 映射Y, bool 是否有效
func mapSampleCoord(x, y, w, h int, spread SpreadMode) (int, int, bool) {
	switch spread {
	case SpreadRepeat:
		x = ((x % w) + w) % w
		y = ((y % h) + h) % h
		return x, y, true
	case SpreadReflect:
		x = reflectIndex(x, w)
		y = reflectIndex(y, h)
		return x, y, true
	case SpreadNone:
		if x < 0 || y < 0 || x >= w || y >= h {
			return 0, 0, false
		}
		return x, y, true
	default:
		return min(max(x, 0), w-1), min(max(y, 0), h-1), true
	}
}

// reflectIndex 将越界像素索引镜像反射回[0,n-1]
// 入参: i 原始索引, n 长度
// 返回: int 合法索引
func reflectIndex(i, n int) int {
	if n <= 1 {
		return 0
	}
	period := 2 * n
	i = ((i % period) + period) % period
	if i >= n {
		return period - 1 - i
	}
	return i
}

// catmullRom 计算Catmull-Rom三次样条核权重
// 入参: x 偏移距离
// 返回: float64 权重值
func catmullRom(x float64) float64 {
	x = math.Abs(x)
	if x < 1 {
		return 1.5*x*x*x - 2.5*x*x + 1
	}
	if x < 2 {
		return -0.5*x*x*x + 2.5*x*x - 4*x + 2
	}
	return 0
}

// buildAxisPlanInto 预计算一维重采样权重表并复用目标plan切片，支持Nearest/Bilinear/Bicubic/BoxArea与镜像缩放
// 入参: plan 目标计划指针, dstMin 目标起始像素, dstMax 目标结束像素, dstOrigin 逻辑矩形起点, dstSpan 逻辑矩形跨度, srcLen 源轴长度, invScale 逆矩阵缩放分量, invTrans 逆矩阵平移分量, filter 重采样模式, boxArea 是否启用盒式降采, scale 降采倍率
func buildAxisPlanInto(plan *axisPlan, dstMin, dstMax int, dstOrigin, dstSpan float64, srcLen int, invScale, invTrans float64, filter FilterMode, boxArea bool, scale float64) {
	plan.dst = plan.dst[:0]
	plan.tapOff = plan.tapOff[:0]
	plan.tapLen = plan.tapLen[:0]
	plan.taps = plan.taps[:0]
	plan.minSrc = srcLen
	plan.maxSrc = -1
	count := dstMax - dstMin
	if count <= 0 || srcLen <= 0 || dstSpan <= 0 {
		return
	}
	toPix := float64(srcLen) / dstSpan
	clampSrc := func(i int) int {
		if i < 0 {
			return 0
		}
		if i >= srcLen {
			return srcLen - 1
		}
		return i
	}
	pushTap := func(i int, w float32) {
		ci := clampSrc(i)
		if ci < plan.minSrc {
			plan.minSrc = ci
		}
		if ci > plan.maxSrc {
			plan.maxSrc = ci
		}
		plan.taps = append(plan.taps, axisTap{idx: ci, w: w})
	}
	dstEnd := dstOrigin + dstSpan
	for d := dstMin; d < dstMax; d++ {
		lp := invScale*(float64(d)+0.5) + invTrans
		if lp < dstOrigin || lp > dstEnd {
			continue
		}
		u := (lp - dstOrigin) * toPix
		off := len(plan.taps)
		if boxArea {
			h := min(max(scale*0.5, 0.5), 16)
			i0, i1 := int(math.Floor(u-h)), int(math.Floor(u+h))
			n := i1 - i0 + 1
			if n <= 0 {
				continue
			}
			w := float32(1.0 / float64(n))
			for i := i0; i <= i1; i++ {
				pushTap(i, w)
			}
		} else {
			switch filter {
			case FilterNearest:
				pushTap(int(math.Floor(u)), 1)
			case FilterBicubic:
				f := u - 0.5
				i0 := int(math.Floor(f))
				t := f - float64(i0)
				for k := range 4 {
					pushTap(i0+k-1, float32(catmullRom(float64(k-1)-t)))
				}
			default:
				f := u - 0.5
				i0 := int(math.Floor(f))
				t := float32(f - float64(i0))
				pushTap(i0, 1-t)
				pushTap(i0+1, t)
			}
		}
		plan.dst = append(plan.dst, d)
		plan.tapOff = append(plan.tapOff, off)
		plan.tapLen = append(plan.tapLen, len(plan.taps)-off)
	}
}

// blendPremulPixel32SWAR 对单个打包预乘RGBA8像素执行SourceOver无分支SWAR混合
// 入参: dst 目标4字节切片, s 源小端打包RGBA8像素
func blendPremulPixel32SWAR(dst []byte, s uint32) {
	sa := s >> 24
	if sa == 0 {
		return
	}
	if sa == 255 {
		binary.LittleEndian.PutUint32(dst, s)
		return
	}
	sr := s & 0xFF
	sg := (s >> 8) & 0xFF
	sb := (s >> 16) & 0xFF
	inv := 255 - sa
	if sr <= sa && sg <= sa && sb <= sa {
		d := binary.LittleEndian.Uint32(dst)
		rb := (d&0x00FF00FF)*inv + 0x00800080
		rb = ((rb + ((rb >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF
		ga := ((d>>8)&0x00FF00FF)*inv + 0x00800080
		ga = ((ga + ((ga >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF
		binary.LittleEndian.PutUint32(dst, ((sr|sb<<16)+rb)|(((sg|sa<<16)+ga)<<8))
		return
	}
	dst[0] = uint8(min(255, sr+div255(uint32(dst[0])*inv)))
	dst[1] = uint8(min(255, sg+div255(uint32(dst[1])*inv)))
	dst[2] = uint8(min(255, sb+div255(uint32(dst[2])*inv)))
	dst[3] = uint8(min(255, sa+div255(uint32(dst[3])*inv)))
}

// blendPremulRowRGBA8SWAR 将源RGBA8预乘行按SourceOver混合到目标行，对不透明连续块直接拷贝
// 入参: dst 目标行切片, src 源行切片, count 像素数
func blendPremulRowRGBA8SWAR(dst, src []byte, count int) {
	n := count * 4
	_ = dst[n-1]
	_ = src[n-1]
	i := 0
	for i < n {
		runStart := i
		for i+16 <= n && src[i+3]&src[i+7]&src[i+11]&src[i+15] == 255 {
			i += 16
		}
		for i < n && src[i+3] == 255 {
			i += 4
		}
		if i > runStart {
			copy(dst[runStart:i], src[runStart:i])
		}
		for i < n && src[i+3] == 0 {
			i += 4
		}
		for i < n {
			sa := src[i+3]
			if sa == 0 || sa == 255 {
				break
			}
			blendPremulPixel32SWAR(dst[i:], binary.LittleEndian.Uint32(src[i:]))
			i += 4
		}
	}
}

// drawAxisAlignedImage 对无错切的0°/90°/180°/270°轴对齐图像执行可分离两遍高速缩放与合成
// 入参: cmd 图像指令, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 可选裁剪掩码, ks 可选挖空状态
// 返回: bool 是否命中并完成可分离快路径
func drawAxisAlignedImage(cmd *compiledOp, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, ks *knockoutState) bool {
	pre := cmd.imgPlan
	if pre == nil {
		return false
	}
	src := cmd.surface
	if src == nil || src.Width <= 0 || src.Height <= 0 {
		return true
	}
	xPlanVal, okX := sliceAxisPlan(&pre.xPlan, clipRect.Min.X, clipRect.Max.X)
	if !okX {
		return true
	}
	yPlanVal, okY := sliceAxisPlan(&pre.yPlan, clipRect.Min.Y, clipRect.Max.Y)
	if !okY {
		return true
	}
	axis0, axis90, boxArea, filter := pre.axis0, pre.axis90, pre.boxArea, pre.filter
	copy11, offX, offY := pre.copy11, pre.offX, pre.offY
	xPlan := &xPlanVal
	yPlan := &yPlanVal
	blend := cmd.blend
	fastSrcRGBA8 := src.Format == PixelRGBA8Premul
	fastSrcRGBA16 := src.Format == PixelRGBA16Premul
	fastDstRGBA8 := ks == nil && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() && (src.Space.IsSRGB() || src.Space.IsLinear())
	opacity := cmd.opacity
	if copy11 && fastSrcRGBA8 && fastDstRGBA8 && blend == BlendNormal && clipMask == nil && opacity == 1 {
		x0 := xPlan.dst[0]
		count := len(xPlan.dst)
		sx0 := (x0 + offX) * 4
		dx0 := (x0 - origin.X) * 4
		rowBytes := count * 4
		if src.Opaque {
			for _, y := range yPlan.dst {
				sOff := (y+offY)*src.Stride + sx0
				dOff := (y-origin.Y)*target.Stride + dx0
				copy(target.Data[dOff:dOff+rowBytes], src.Data[sOff:sOff+rowBytes])
			}
			return true
		}
		for _, y := range yPlan.dst {
			sOff := (y+offY)*src.Stride + sx0
			dOff := (y-origin.Y)*target.Stride + dx0
			blendPremulRowRGBA8SWAR(target.Data[dOff:dOff+rowBytes], src.Data[sOff:sOff+rowBytes], count)
		}
		return true
	}
	var sc *imageTileScratch
	if axis0 && !boxArea && filter == FilterNearest && fastSrcRGBA8 && fastDstRGBA8 && blend == BlendNormal && clipMask == nil && opacity == 1 {
		outW := len(xPlan.dst)
		var stackOffs [tileSize]int
		var xOffs []int
		if outW <= tileSize {
			xOffs = stackOffs[:outW]
		} else {
			sc = imageTileScratchPool.Get().(*imageTileScratch)
			if cap(sc.srcOffs) < outW {
				sc.srcOffs = make([]int, outW)
			}
			xOffs = sc.srcOffs[:outW]
		}
		for xi := range outW {
			xOffs[xi] = xPlan.taps[xPlan.tapOff[xi]].idx * 4
		}
		contiguousX := xPlan.dst[outW-1]-xPlan.dst[0]+1 == outW
		if src.Opaque {
			if contiguousX {
				dx0 := (xPlan.dst[0] - origin.X) * 4
				for yi, y := range yPlan.dst {
					sy := yPlan.taps[yPlan.tapOff[yi]].idx
					sRow := src.Data[sy*src.Stride:]
					dRow := target.Data[(y-origin.Y)*target.Stride+dx0:]
					xi := 0
					for ; xi+4 <= outW; xi += 4 {
						do := xi * 4
						binary.LittleEndian.PutUint32(dRow[do:], binary.LittleEndian.Uint32(sRow[xOffs[xi]:]))
						binary.LittleEndian.PutUint32(dRow[do+4:], binary.LittleEndian.Uint32(sRow[xOffs[xi+1]:]))
						binary.LittleEndian.PutUint32(dRow[do+8:], binary.LittleEndian.Uint32(sRow[xOffs[xi+2]:]))
						binary.LittleEndian.PutUint32(dRow[do+12:], binary.LittleEndian.Uint32(sRow[xOffs[xi+3]:]))
					}
					for ; xi < outW; xi++ {
						binary.LittleEndian.PutUint32(dRow[xi*4:], binary.LittleEndian.Uint32(sRow[xOffs[xi]:]))
					}
				}
			} else {
				for yi, y := range yPlan.dst {
					sy := yPlan.taps[yPlan.tapOff[yi]].idx
					sRow := src.Data[sy*src.Stride:]
					dRow := target.Data[(y-origin.Y)*target.Stride:]
					for xi, x := range xPlan.dst {
						binary.LittleEndian.PutUint32(dRow[(x-origin.X)*4:], binary.LittleEndian.Uint32(sRow[xOffs[xi]:]))
					}
				}
			}
		} else {
			if contiguousX {
				dx0 := (xPlan.dst[0] - origin.X) * 4
				for yi, y := range yPlan.dst {
					sy := yPlan.taps[yPlan.tapOff[yi]].idx
					sRow := src.Data[sy*src.Stride:]
					dRow := target.Data[(y-origin.Y)*target.Stride+dx0 : (y-origin.Y)*target.Stride+dx0+outW*4]
					for xi := range outW {
						s := binary.LittleEndian.Uint32(sRow[xOffs[xi]:])
						if s >= 0xFF000000 {
							binary.LittleEndian.PutUint32(dRow[xi*4:], s)
						} else if s >= 0x01000000 {
							blendPremulPixel32SWAR(dRow[xi*4:], s)
						}
					}
				}
			} else {
				for yi, y := range yPlan.dst {
					sy := yPlan.taps[yPlan.tapOff[yi]].idx
					sRow := src.Data[sy*src.Stride:]
					dRow := target.Data[(y-origin.Y)*target.Stride:]
					for xi, x := range xPlan.dst {
						s := binary.LittleEndian.Uint32(sRow[xOffs[xi]:])
						if s >= 0xFF000000 {
							binary.LittleEndian.PutUint32(dRow[(x-origin.X)*4:], s)
						} else if s >= 0x01000000 {
							blendPremulPixel32SWAR(dRow[(x-origin.X)*4:], s)
						}
					}
				}
			}
		}
		if sc != nil {
			releaseImageTileScratch(sc)
		}
		return true
	}
	sc = imageTileScratchPool.Get().(*imageTileScratch)
	defer releaseImageTileScratch(sc)
	const inv255 = float32(1.0 / 255.0)
	const inv65535 = float32(1.0 / 65535.0)
	tw := tileRect.Dx()
	clampCubic := !boxArea && filter == FilterBicubic
	resampleRowNormalized := func(plan *axisPlan, sy int, hRow []Color) {
		outN := len(plan.dst)
		if fastSrcRGBA8 {
			sRow := src.Data[sy*src.Stride:]
			for i := range outN {
				off := plan.tapOff[i]
				end := off + plan.tapLen[i]
				var r, g, b, a float32
				for ti := off; ti < end; ti++ {
					tap := plan.taps[ti]
					so := tap.idx * 4
					w := tap.w
					r += float32(sRow[so]) * w
					g += float32(sRow[so+1]) * w
					b += float32(sRow[so+2]) * w
					a += float32(sRow[so+3]) * w
				}
				hRow[i] = Color{R: r * inv255, G: g * inv255, B: b * inv255, A: a * inv255}
			}
			return
		}
		if fastSrcRGBA16 {
			sRow := src.Data[sy*src.Stride:]
			for i := range outN {
				off := plan.tapOff[i]
				end := off + plan.tapLen[i]
				var r, g, b, a float32
				for ti := off; ti < end; ti++ {
					tap := plan.taps[ti]
					so := tap.idx * 8
					w := tap.w
					r += float32(binary.LittleEndian.Uint16(sRow[so:])) * w
					g += float32(binary.LittleEndian.Uint16(sRow[so+2:])) * w
					b += float32(binary.LittleEndian.Uint16(sRow[so+4:])) * w
					a += float32(binary.LittleEndian.Uint16(sRow[so+6:])) * w
				}
				hRow[i] = Color{R: r * inv65535, G: g * inv65535, B: b * inv65535, A: a * inv65535}
			}
			return
		}
		for i := range outN {
			off := plan.tapOff[i]
			end := off + plan.tapLen[i]
			var r, g, b, a float32
			for ti := off; ti < end; ti++ {
				tap := plan.taps[ti]
				p := src.PixelPremulAt(tap.idx, sy)
				w := tap.w
				r += p.R * w
				g += p.G * w
				b += p.B * w
				a += p.A * w
			}
			hRow[i] = Color{R: r, G: g, B: b, A: a}
		}
	}
	if axis90 {
		outH := len(yPlan.dst)
		spanY := xPlan.maxSrc - xPlan.minSrc + 1
		slots := nextPow2(min(spanY, xPlan.maxSrcSpan()))
		slotMask := slots - 1
		needHoriz := slots * outH
		if cap(sc.horiz) < needHoriz {
			sc.horiz = make([]Color, needHoriz)
		}
		horiz := sc.horiz[:needHoriz]
		slotTag := sc.prepareRingSlots(slots)
		var tapCols [64][]Color
		var tapW [64]float32
		for xi, x := range xPlan.dst {
			xOff := xPlan.tapOff[xi]
			nTaps := xPlan.tapLen[xi]
			xEnd := xOff + nTaps
			for ti := xOff; ti < xEnd; ti++ {
				sy := xPlan.taps[ti].idx
				slot := (sy - xPlan.minSrc) & slotMask
				if slotTag[slot] != sy {
					resampleRowNormalized(yPlan, sy, horiz[slot*outH:(slot+1)*outH])
					slotTag[slot] = sy
				}
			}
			useStack := nTaps <= len(tapCols)
			if useStack {
				for k := range nTaps {
					tap := xPlan.taps[xOff+k]
					slot := (tap.idx - xPlan.minSrc) & slotMask
					tapCols[k] = horiz[slot*outH : (slot+1)*outH]
					tapW[k] = tap.w
				}
			}
			dx := x - origin.X
			mx := x - tileRect.Min.X
			for yi, y := range yPlan.dst {
				dy := y - origin.Y
				cov := uint8(255)
				if clipMask != nil {
					cov = clipMask[(y-tileRect.Min.Y)*tw+mx]
					if cov == 0 {
						continue
					}
				}
				var pm Color
				if useStack {
					for k := range nTaps {
						p := tapCols[k][yi]
						w := tapW[k]
						pm.R += p.R * w
						pm.G += p.G * w
						pm.B += p.B * w
						pm.A += p.A * w
					}
				} else {
					for ti := xOff; ti < xEnd; ti++ {
						tap := xPlan.taps[ti]
						slot := (tap.idx - xPlan.minSrc) & slotMask
						p := horiz[slot*outH+yi]
						w := tap.w
						pm.R += p.R * w
						pm.G += p.G * w
						pm.B += p.B * w
						pm.A += p.A * w
					}
				}
				if clampCubic {
					pm.A = clampUnit32(pm.A)
					pm.R = min(max(pm.R, 0), pm.A)
					pm.G = min(max(pm.G, 0), pm.A)
					pm.B = min(max(pm.B, 0), pm.A)
				}
				if opacity < 1 {
					pm.R *= opacity
					pm.G *= opacity
					pm.B *= opacity
					pm.A *= opacity
				}
				if ks != nil {
					writeKnockoutPremulPixel(ks, target, dx, dy, pm, src.Space, float32(cov)*inv255, blend)
					continue
				}
				if pm.A <= 1e-6 && blend == BlendNormal {
					continue
				}
				if fastDstRGBA8 {
					r8 := clampByte(float64(pm.R) * 255.0)
					g8 := clampByte(float64(pm.G) * 255.0)
					b8 := clampByte(float64(pm.B) * 255.0)
					a8 := clampByte(float64(pm.A) * 255.0)
					blendPixelRGBA8(target.Data[dy*target.Stride+dx*4:], r8, g8, b8, a8, cov, blend)
					continue
				}
				writeBlendedPremulPixelInSpace(target, dx, dy, pm, src.Space, cov, blend)
			}
		}
		return true
	}
	outW := len(xPlan.dst)
	spanY := yPlan.maxSrc - yPlan.minSrc + 1
	slots := nextPow2(min(spanY, yPlan.maxSrcSpan()))
	slotMask := slots - 1
	if fastSrcRGBA8 && fastDstRGBA8 && !boxArea && filter == FilterBilinear && src.Opaque && clipMask == nil && opacity == 1 && blend == BlendNormal {
		needRGB := slots * outW
		if cap(sc.horizRGB) < needRGB {
			sc.horizRGB = make([][3]float32, needRGB)
		}
		horizRGB := sc.horizRGB[:needRGB]
		slotTag := sc.prepareRingSlots(slots)
		contiguousX := xPlan.dst[outW-1]-xPlan.dst[0]+1 == outW
		dx0 := (xPlan.dst[0] - origin.X) * 4
		xTaps := xPlan.taps[xPlan.tapOff[0] : xPlan.tapOff[0]+outW*2]
		for yi, y := range yPlan.dst {
			yOff := yPlan.tapOff[yi]
			t0 := yPlan.taps[yOff]
			t1 := yPlan.taps[yOff+1]
			for _, sy := range [2]int{t0.idx, t1.idx} {
				slot := (sy - yPlan.minSrc) & slotMask
				if slotTag[slot] != sy {
					hRow := horizRGB[slot*outW : (slot+1)*outW]
					sRow := src.Data[sy*src.Stride:]
					for xi := range outW {
						xt0 := xTaps[xi*2]
						xt1 := xTaps[xi*2+1]
						o0, o1 := xt0.idx*4, xt1.idx*4
						w0, w1 := xt0.w, xt1.w
						hRow[xi] = [3]float32{
							float32(sRow[o0])*w0 + float32(sRow[o1])*w1,
							float32(sRow[o0+1])*w0 + float32(sRow[o1+1])*w1,
							float32(sRow[o0+2])*w0 + float32(sRow[o1+2])*w1,
						}
					}
					slotTag[slot] = sy
				}
			}
			dy := y - origin.Y
			r0 := horizRGB[((t0.idx-yPlan.minSrc)&slotMask)*outW : ((t0.idx-yPlan.minSrc)&slotMask+1)*outW]
			r1 := horizRGB[((t1.idx-yPlan.minSrc)&slotMask)*outW : ((t1.idx-yPlan.minSrc)&slotMask+1)*outW]
			w0, w1 := t0.w, t1.w
			if contiguousX {
				dRow := target.Data[dy*target.Stride+dx0 : dy*target.Stride+dx0+outW*4]
				for xi := range outW {
					p0, p1 := r0[xi], r1[xi]
					r8 := uint32(p0[0]*w0 + p1[0]*w1 + 0.5)
					g8 := uint32(p0[1]*w0 + p1[1]*w1 + 0.5)
					b8 := uint32(p0[2]*w0 + p1[2]*w1 + 0.5)
					if r8 > 255 {
						r8 = 255
					}
					if g8 > 255 {
						g8 = 255
					}
					if b8 > 255 {
						b8 = 255
					}
					binary.LittleEndian.PutUint32(dRow[xi*4:], r8|g8<<8|b8<<16|0xFF000000)
				}
			} else {
				dRow := target.Data[dy*target.Stride:]
				for xi, x := range xPlan.dst {
					p0, p1 := r0[xi], r1[xi]
					r8 := uint32(p0[0]*w0 + p1[0]*w1 + 0.5)
					g8 := uint32(p0[1]*w0 + p1[1]*w1 + 0.5)
					b8 := uint32(p0[2]*w0 + p1[2]*w1 + 0.5)
					if r8 > 255 {
						r8 = 255
					}
					if g8 > 255 {
						g8 = 255
					}
					if b8 > 255 {
						b8 = 255
					}
					binary.LittleEndian.PutUint32(dRow[(x-origin.X)*4:], r8|g8<<8|b8<<16|0xFF000000)
				}
			}
		}
		return true
	}
	if fastSrcRGBA8 && fastDstRGBA8 && boxArea && src.Opaque && clipMask == nil && opacity == 1 && blend == BlendNormal {
		needRGB := slots * outW
		if cap(sc.horizRGB) < needRGB {
			sc.horizRGB = make([][3]float32, needRGB)
		}
		horizRGB := sc.horizRGB[:needRGB]
		slotTag := sc.prepareRingSlots(slots)
		var tapRows [64][][3]float32
		contiguousX := xPlan.dst[outW-1]-xPlan.dst[0]+1 == outW
		dx0 := (xPlan.dst[0] - origin.X) * 4
		for yi, y := range yPlan.dst {
			yOff := yPlan.tapOff[yi]
			nTaps := yPlan.tapLen[yi]
			yEnd := yOff + nTaps
			for ti := yOff; ti < yEnd; ti++ {
				sy := yPlan.taps[ti].idx
				slot := (sy - yPlan.minSrc) & slotMask
				if slotTag[slot] != sy {
					hRow := horizRGB[slot*outW : (slot+1)*outW]
					sRow := src.Data[sy*src.Stride:]
					for xi := range outW {
						off := xPlan.tapOff[xi]
						end := off + xPlan.tapLen[xi]
						w := xPlan.taps[off].w
						var sr, sg, sb uint32
						for xti := off; xti < end; xti++ {
							so := xPlan.taps[xti].idx * 4
							sr += uint32(sRow[so])
							sg += uint32(sRow[so+1])
							sb += uint32(sRow[so+2])
						}
						hRow[xi] = [3]float32{float32(sr) * w, float32(sg) * w, float32(sb) * w}
					}
					slotTag[slot] = sy
				}
			}
			useStack := nTaps <= len(tapRows)
			if useStack {
				for k := range nTaps {
					slot := (yPlan.taps[yOff+k].idx - yPlan.minSrc) & slotMask
					tapRows[k] = horizRGB[slot*outW : (slot+1)*outW]
				}
			}
			dy := y - origin.Y
			wy := yPlan.taps[yOff].w
			var dRow []byte
			if contiguousX {
				dRow = target.Data[dy*target.Stride+dx0 : dy*target.Stride+dx0+outW*4]
			} else {
				dRow = target.Data[dy*target.Stride:]
			}
			for xi, x := range xPlan.dst {
				var r, g, b float32
				if useStack {
					for k := range nTaps {
						p := tapRows[k][xi]
						r += p[0]
						g += p[1]
						b += p[2]
					}
				} else {
					for ti := yOff; ti < yEnd; ti++ {
						slot := (yPlan.taps[ti].idx - yPlan.minSrc) & slotMask
						p := horizRGB[slot*outW+xi]
						r += p[0]
						g += p[1]
						b += p[2]
					}
				}
				r8 := uint32(r*wy + 0.5)
				g8 := uint32(g*wy + 0.5)
				b8 := uint32(b*wy + 0.5)
				if r8 > 255 {
					r8 = 255
				}
				if g8 > 255 {
					g8 = 255
				}
				if b8 > 255 {
					b8 = 255
				}
				if contiguousX {
					binary.LittleEndian.PutUint32(dRow[xi*4:], r8|g8<<8|b8<<16|0xFF000000)
				} else {
					binary.LittleEndian.PutUint32(dRow[(x-origin.X)*4:], r8|g8<<8|b8<<16|0xFF000000)
				}
			}
		}
		return true
	}
	needHoriz := slots * outW
	if cap(sc.horiz) < needHoriz {
		sc.horiz = make([]Color, needHoriz)
	}
	horiz := sc.horiz[:needHoriz]
	slotTag := sc.prepareRingSlots(slots)
	if fastSrcRGBA8 && fastDstRGBA8 && !boxArea && filter == FilterBilinear && clipMask == nil && opacity == 1 && blend == BlendNormal {
		xTaps := xPlan.taps[xPlan.tapOff[0] : xPlan.tapOff[0]+outW*2]
		contiguousX := xPlan.dst[outW-1]-xPlan.dst[0]+1 == outW
		dx0 := (xPlan.dst[0] - origin.X) * 4
		for yi, y := range yPlan.dst {
			yOff := yPlan.tapOff[yi]
			t0 := yPlan.taps[yOff]
			t1 := yPlan.taps[yOff+1]
			for _, sy := range [2]int{t0.idx, t1.idx} {
				slot := (sy - yPlan.minSrc) & slotMask
				if slotTag[slot] != sy {
					hRow := horiz[slot*outW : (slot+1)*outW]
					sRow := src.Data[sy*src.Stride:]
					for xi := range outW {
						xt0 := xTaps[xi*2]
						xt1 := xTaps[xi*2+1]
						o0, o1 := xt0.idx*4, xt1.idx*4
						w0, w1 := xt0.w, xt1.w
						hRow[xi] = Color{
							R: float32(sRow[o0])*w0 + float32(sRow[o1])*w1,
							G: float32(sRow[o0+1])*w0 + float32(sRow[o1+1])*w1,
							B: float32(sRow[o0+2])*w0 + float32(sRow[o1+2])*w1,
							A: float32(sRow[o0+3])*w0 + float32(sRow[o1+3])*w1,
						}
					}
					slotTag[slot] = sy
				}
			}
			dy := y - origin.Y
			r0 := horiz[((t0.idx-yPlan.minSrc)&slotMask)*outW : ((t0.idx-yPlan.minSrc)&slotMask+1)*outW]
			r1 := horiz[((t1.idx-yPlan.minSrc)&slotMask)*outW : ((t1.idx-yPlan.minSrc)&slotMask+1)*outW]
			w0, w1 := t0.w, t1.w
			var dRow []byte
			if contiguousX {
				dRow = target.Data[dy*target.Stride+dx0 : dy*target.Stride+dx0+outW*4]
			} else {
				dRow = target.Data[dy*target.Stride:]
			}
			for xi, x := range xPlan.dst {
				p0, p1 := r0[xi], r1[xi]
				af := p0.A*w0 + p1.A*w1
				if af < 0.5 {
					continue
				}
				a8 := uint32(af + 0.5)
				if a8 > 255 {
					a8 = 255
				}
				r8 := uint32(p0.R*w0 + p1.R*w1 + 0.5)
				g8 := uint32(p0.G*w0 + p1.G*w1 + 0.5)
				b8 := uint32(p0.B*w0 + p1.B*w1 + 0.5)
				if r8 > 255 {
					r8 = 255
				}
				if g8 > 255 {
					g8 = 255
				}
				if b8 > 255 {
					b8 = 255
				}
				do := xi * 4
				if !contiguousX {
					do = (x - origin.X) * 4
				}
				blendPremulPixel32SWAR(dRow[do:], r8|g8<<8|b8<<16|a8<<24)
			}
		}
		return true
	}
	var tapRows [64][]Color
	var tapW [64]float32
	if fastSrcRGBA8 && fastDstRGBA8 && boxArea && clipMask == nil && opacity == 1 && blend == BlendNormal {
		for yi, y := range yPlan.dst {
			yOff := yPlan.tapOff[yi]
			nTaps := yPlan.tapLen[yi]
			yEnd := yOff + nTaps
			for ti := yOff; ti < yEnd; ti++ {
				sy := yPlan.taps[ti].idx
				slot := (sy - yPlan.minSrc) & slotMask
				if slotTag[slot] != sy {
					hRow := horiz[slot*outW : (slot+1)*outW]
					sRow := src.Data[sy*src.Stride:]
					for xi := range outW {
						off := xPlan.tapOff[xi]
						end := off + xPlan.tapLen[xi]
						w := xPlan.taps[off].w
						var sr, sg, sb, sa uint32
						for xti := off; xti < end; xti++ {
							so := xPlan.taps[xti].idx * 4
							sr += uint32(sRow[so])
							sg += uint32(sRow[so+1])
							sb += uint32(sRow[so+2])
							sa += uint32(sRow[so+3])
						}
						hRow[xi] = Color{R: float32(sr) * w, G: float32(sg) * w, B: float32(sb) * w, A: float32(sa) * w}
					}
					slotTag[slot] = sy
				}
			}
			useStack := nTaps <= len(tapRows)
			if useStack {
				for k := range nTaps {
					slot := (yPlan.taps[yOff+k].idx - yPlan.minSrc) & slotMask
					tapRows[k] = horiz[slot*outW : (slot+1)*outW]
				}
			}
			dy := y - origin.Y
			dRow := target.Data[dy*target.Stride:]
			wy := yPlan.taps[yOff].w
			for xi, x := range xPlan.dst {
				var r, g, b, a float32
				if useStack {
					for k := range nTaps {
						p := tapRows[k][xi]
						r += p.R
						g += p.G
						b += p.B
						a += p.A
					}
				} else {
					for ti := yOff; ti < yEnd; ti++ {
						slot := (yPlan.taps[ti].idx - yPlan.minSrc) & slotMask
						p := horiz[slot*outW+xi]
						r += p.R
						g += p.G
						b += p.B
						a += p.A
					}
				}
				af := a * wy
				if af < 0.5 {
					continue
				}
				a8 := uint32(af + 0.5)
				if a8 > 255 {
					a8 = 255
				}
				r8 := uint32(r*wy + 0.5)
				g8 := uint32(g*wy + 0.5)
				b8 := uint32(b*wy + 0.5)
				if r8 > 255 {
					r8 = 255
				}
				if g8 > 255 {
					g8 = 255
				}
				if b8 > 255 {
					b8 = 255
				}
				do := (x - origin.X) * 4
				blendPremulPixel32SWAR(dRow[do:], r8|g8<<8|b8<<16|a8<<24)
			}
		}
		return true
	}
	for yi, y := range yPlan.dst {
		yOff := yPlan.tapOff[yi]
		nTaps := yPlan.tapLen[yi]
		yEnd := yOff + nTaps
		for ti := yOff; ti < yEnd; ti++ {
			sy := yPlan.taps[ti].idx
			slot := (sy - yPlan.minSrc) & slotMask
			if slotTag[slot] != sy {
				resampleRowNormalized(xPlan, sy, horiz[slot*outW:(slot+1)*outW])
				slotTag[slot] = sy
			}
		}
		useStack := nTaps <= len(tapRows)
		if useStack {
			for k := range nTaps {
				tap := yPlan.taps[yOff+k]
				slot := (tap.idx - yPlan.minSrc) & slotMask
				tapRows[k] = horiz[slot*outW : (slot+1)*outW]
				tapW[k] = tap.w
			}
		}
		dy := y - origin.Y
		mRow := (y - tileRect.Min.Y) * tw
		var dRow []byte
		if fastDstRGBA8 {
			dRow = target.Data[dy*target.Stride:]
		}
		for xi, x := range xPlan.dst {
			cov := uint8(255)
			if clipMask != nil {
				cov = clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
			}
			var pm Color
			if useStack {
				for k := range nTaps {
					p := tapRows[k][xi]
					w := tapW[k]
					pm.R += p.R * w
					pm.G += p.G * w
					pm.B += p.B * w
					pm.A += p.A * w
				}
			} else {
				for ti := yOff; ti < yEnd; ti++ {
					tap := yPlan.taps[ti]
					slot := (tap.idx - yPlan.minSrc) & slotMask
					p := horiz[slot*outW+xi]
					w := tap.w
					pm.R += p.R * w
					pm.G += p.G * w
					pm.B += p.B * w
					pm.A += p.A * w
				}
			}
			if clampCubic {
				pm.A = clampUnit32(pm.A)
				pm.R = min(max(pm.R, 0), pm.A)
				pm.G = min(max(pm.G, 0), pm.A)
				pm.B = min(max(pm.B, 0), pm.A)
			}
			if opacity < 1 {
				pm.R *= opacity
				pm.G *= opacity
				pm.B *= opacity
				pm.A *= opacity
			}
			if ks != nil {
				writeKnockoutPremulPixel(ks, target, x-origin.X, dy, pm, src.Space, float32(cov)*inv255, blend)
				continue
			}
			if pm.A <= 1e-6 && blend == BlendNormal {
				continue
			}
			if fastDstRGBA8 {
				r8 := clampByte(float64(pm.R) * 255.0)
				g8 := clampByte(float64(pm.G) * 255.0)
				b8 := clampByte(float64(pm.B) * 255.0)
				a8 := clampByte(float64(pm.A) * 255.0)
				blendPixelRGBA8(dRow[(x-origin.X)*4:], r8, g8, b8, a8, cov, blend)
				continue
			}
			writeBlendedPremulPixelInSpace(target, x-origin.X, dy, pm, src.Space, cov, blend)
		}
	}
	return true
}

// drawAxisAlignedMask 对0°/90°/180°/270°轴对齐纯色Alpha8掩码执行可分离两遍高速染色与合成
// 入参: cmd 掩码指令, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 可选裁剪掩码, solidCol 预计算纯色
// 返回: bool 是否命中并完成可分离快路径
func drawAxisAlignedMask(cmd *compiledOp, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, solidCol Color) bool {
	if target.Format != PixelRGBA8Premul || !target.Space.IsSRGB() {
		return false
	}
	mask := cmd.surface
	if mask == nil || mask.Format != PixelAlpha8 || mask.Width <= 0 || mask.Height <= 0 {
		return false
	}
	inv := cmd.invMatrix
	if !inv.IsAffine() {
		return false
	}
	axis0 := math.Abs(inv[1]) <= 1e-12 && math.Abs(inv[3]) <= 1e-12
	axis90 := !axis0 && math.Abs(inv[0]) <= 1e-12 && math.Abs(inv[4]) <= 1e-12
	if !axis0 && !axis90 {
		return false
	}
	dstW, dstH := cmd.dstRect.Width(), cmd.dstRect.Height()
	if dstW <= 0 || dstH <= 0 {
		return true
	}
	px := solidCol.ToRGBA8()
	if px.A == 0 && cmd.blend == BlendNormal {
		return true
	}
	sxToPix := float64(mask.Width) / dstW
	syToPix := float64(mask.Height) / dstH
	var scaleU, scaleV float64
	if axis0 {
		scaleU = math.Abs(inv[0]) * sxToPix
		scaleV = math.Abs(inv[4]) * syToPix
	} else {
		scaleU = math.Abs(inv[1]) * sxToPix
		scaleV = math.Abs(inv[3]) * syToPix
	}
	filter := cmd.filter
	boxArea := false
	if filter == FilterAuto {
		if scaleU > 1.5 || scaleV > 1.5 {
			boxArea = true
		} else {
			filter = FilterBilinear
		}
	}
	sc := imageTileScratchPool.Get().(*imageTileScratch)
	defer releaseImageTileScratch(sc)
	if axis0 {
		buildAxisPlanInto(&sc.xPlan, clipRect.Min.X, clipRect.Max.X, cmd.dstRect.Min.X, dstW, mask.Width, inv[0], inv[2], filter, boxArea, scaleU)
		if len(sc.xPlan.dst) == 0 {
			return true
		}
		buildAxisPlanInto(&sc.yPlan, clipRect.Min.Y, clipRect.Max.Y, cmd.dstRect.Min.Y, dstH, mask.Height, inv[4], inv[5], filter, boxArea, scaleV)
		if len(sc.yPlan.dst) == 0 {
			return true
		}
	} else {
		buildAxisPlanInto(&sc.yPlan, clipRect.Min.Y, clipRect.Max.Y, cmd.dstRect.Min.X, dstW, mask.Width, inv[1], inv[2], filter, boxArea, scaleU)
		if len(sc.yPlan.dst) == 0 {
			return true
		}
		buildAxisPlanInto(&sc.xPlan, clipRect.Min.X, clipRect.Max.X, cmd.dstRect.Min.Y, dstH, mask.Height, inv[3], inv[5], filter, boxArea, scaleV)
		if len(sc.xPlan.dst) == 0 {
			return true
		}
	}
	xPlan := &sc.xPlan
	yPlan := &sc.yPlan
	tw := tileRect.Dx()
	blend := cmd.blend
	var tapRows [64][]float32
	var tapW [64]float32
	if axis90 {
		outH := len(yPlan.dst)
		spanY := xPlan.maxSrc - xPlan.minSrc + 1
		slots := nextPow2(min(spanY, xPlan.maxSrcSpan()))
		slotMask := slots - 1
		need := slots * outH
		if cap(sc.maskHoriz) < need {
			sc.maskHoriz = make([]float32, need)
		}
		horiz := sc.maskHoriz[:need]
		slotTag := sc.prepareRingSlots(slots)
		for xi, x := range xPlan.dst {
			xOff := xPlan.tapOff[xi]
			nTaps := xPlan.tapLen[xi]
			xEnd := xOff + nTaps
			for ti := xOff; ti < xEnd; ti++ {
				sy := xPlan.taps[ti].idx
				slot := (sy - xPlan.minSrc) & slotMask
				if slotTag[slot] != sy {
					hRow := horiz[slot*outH : (slot+1)*outH]
					sRow := mask.Data[sy*mask.Stride:]
					for yi := range outH {
						off := yPlan.tapOff[yi]
						end := off + yPlan.tapLen[yi]
						var a float32
						for yti := off; yti < end; yti++ {
							tap := yPlan.taps[yti]
							a += float32(sRow[tap.idx]) * tap.w
						}
						hRow[yi] = a
					}
					slotTag[slot] = sy
				}
			}
			useStack := nTaps <= len(tapRows)
			if useStack {
				for k := range nTaps {
					tap := xPlan.taps[xOff+k]
					slot := (tap.idx - xPlan.minSrc) & slotMask
					tapRows[k] = horiz[slot*outH : (slot+1)*outH]
					tapW[k] = tap.w
				}
			}
			dx := (x - origin.X) * 4
			mx := x - tileRect.Min.X
			for yi, y := range yPlan.dst {
				cov := uint32(255)
				if clipMask != nil {
					cov = uint32(clipMask[(y-tileRect.Min.Y)*tw+mx])
					if cov == 0 {
						continue
					}
				}
				var af float32
				if useStack {
					for k := range nTaps {
						af += tapRows[k][yi] * tapW[k]
					}
				} else {
					for ti := xOff; ti < xEnd; ti++ {
						tap := xPlan.taps[ti]
						slot := (tap.idx - xPlan.minSrc) & slotMask
						af += horiz[slot*outH+yi] * tap.w
					}
				}
				if af < 0.5 {
					continue
				}
				m8 := min(uint32(af+0.5), 255)
				if cov < 255 {
					m8 = div255(m8 * cov)
					if m8 == 0 {
						continue
					}
				}
				dy := y - origin.Y
				blendPixelRGBA8(target.Data[dy*target.Stride+dx:], px.R, px.G, px.B, px.A, uint8(m8), blend)
			}
		}
		return true
	}
	outW := len(xPlan.dst)
	spanY := yPlan.maxSrc - yPlan.minSrc + 1
	slots := nextPow2(min(spanY, yPlan.maxSrcSpan()))
	slotMask := slots - 1
	need := slots * outW
	if cap(sc.maskHoriz) < need {
		sc.maskHoriz = make([]float32, need)
	}
	horiz := sc.maskHoriz[:need]
	slotTag := sc.prepareRingSlots(slots)
	for yi, y := range yPlan.dst {
		yOff := yPlan.tapOff[yi]
		nTaps := yPlan.tapLen[yi]
		yEnd := yOff + nTaps
		for ti := yOff; ti < yEnd; ti++ {
			sy := yPlan.taps[ti].idx
			slot := (sy - yPlan.minSrc) & slotMask
			if slotTag[slot] != sy {
				hRow := horiz[slot*outW : (slot+1)*outW]
				sRow := mask.Data[sy*mask.Stride:]
				for xi := range outW {
					off := xPlan.tapOff[xi]
					end := off + xPlan.tapLen[xi]
					var a float32
					for xti := off; xti < end; xti++ {
						tap := xPlan.taps[xti]
						a += float32(sRow[tap.idx]) * tap.w
					}
					hRow[xi] = a
				}
				slotTag[slot] = sy
			}
		}
		useStack := nTaps <= len(tapRows)
		if useStack {
			for k := range nTaps {
				tap := yPlan.taps[yOff+k]
				slot := (tap.idx - yPlan.minSrc) & slotMask
				tapRows[k] = horiz[slot*outW : (slot+1)*outW]
				tapW[k] = tap.w
			}
		}
		dy := y - origin.Y
		dRow := target.Data[dy*target.Stride:]
		mRow := (y - tileRect.Min.Y) * tw
		for xi, x := range xPlan.dst {
			cov := uint32(255)
			if clipMask != nil {
				cov = uint32(clipMask[mRow+(x-tileRect.Min.X)])
				if cov == 0 {
					continue
				}
			}
			var af float32
			if useStack {
				for k := range nTaps {
					af += tapRows[k][xi] * tapW[k]
				}
			} else {
				for ti := yOff; ti < yEnd; ti++ {
					tap := yPlan.taps[ti]
					slot := (tap.idx - yPlan.minSrc) & slotMask
					af += horiz[slot*outW+xi] * tap.w
				}
			}
			if af < 0.5 {
				continue
			}
			m8 := min(uint32(af+0.5), 255)
			if cov < 255 {
				m8 = div255(m8 * cov)
				if m8 == 0 {
					continue
				}
			}
			blendPixelRGBA8(dRow[(x-origin.X)*4:], px.R, px.G, px.B, px.A, uint8(m8), blend)
		}
	}
	return true
}
