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
	"image"
	"image/color"
	"math"
	"math/bits"
	"runtime"
	"sort"
	"sync"
)

// 定点卷积权重尺度、重采样模式与计划池化上限常量（14位权重和=16384，水平中间保留8位小数存入uint16，垂直右移22位无溢出无clampByte）
const (
	fixedWeightBits                     = 14
	fixedWeightScale                    = 1 << fixedWeightBits
	fixedHorizShift                     = 6
	fixedHorizHalf                      = 1 << (fixedHorizShift - 1)
	fixedHorizHalf64                    = uint64(fixedHorizHalf) | uint64(fixedHorizHalf)<<32
	fixedVertShift                      = 22
	fixedVertHalf                       = 1 << (fixedVertShift - 1)
	maxPooledPlanDst                    = 2048
	maxPooledPlanTap                    = 8192
	maxImageTileScratchBytes            = 512 << 10
	FilterAuto               FilterMode = iota
	FilterNearest
	FilterBilinear
	FilterBicubic
)

// imageTileScratchPool与compiledImagePlanPool复用瓦片级图像缩放临时缓冲与帧级重采样计划
var (
	imageTileScratchPool = sync.Pool{
		New: func() any {
			return &imageTileScratch{}
		},
	}
	compiledImagePlanPool = sync.Pool{
		New: func() any {
			return &compiledImagePlan{}
		},
	}
)

// FilterMode 定义图像纹理重采样插值模式
type FilterMode uint8

// axisTap 保存可分离一维重采样的单个源像素索引、浮点权重与14位定点权重
type axisTap struct {
	idx int
	w   float32
	wi  int32
}

// horizBilinearTap 以12字节紧凑布局保存2-tap双线性水平卷积的成对源索引与打包14位定点权重
type horizBilinearTap struct {
	i0 int32
	i1 int32
	w0 uint16
	w1 uint16
}

// horizCubicTap 以24字节紧凑布局保存4-tap双三次水平卷积的源索引与有符号14位定点权重
type horizCubicTap struct {
	i0, i1, i2, i3 int32
	w0, w1, w2, w3 int16
}

// axisPlan 保存目标轴上各像素对应的一维采样权重表、紧凑双线性/双三次表、非负核标记与源坐标范围
type axisPlan struct {
	dst          []int
	tapOff       []int
	tapLen       []int
	taps         []axisTap
	bilinearTaps []horizBilinearTap
	cubicTaps    []horizCubicTap
	minSrc       int
	maxSrc       int
	nonNegative  bool
	bilinear     bool
	cubic        bool
	nearest      bool
}

// compiledImagePlan 保存帧级预编译的轴对齐图像重采样计划与可选mipmap表面，供全帧所有瓦片只读切片共享
type compiledImagePlan struct {
	axis0    bool
	axis90   bool
	boxX     bool
	boxY     bool
	filter   FilterMode
	copy11   bool
	offX     int
	offY     int
	src      *Surface
	ownedSrc bool
	xPlan    axisPlan
	yPlan    axisPlan
}

// imageTileScratch 复用轴对齐可分离重采样的环形行缓存与一维采样计划
type imageTileScratch struct {
	xPlan     axisPlan
	yPlan     axisPlan
	horiz     []Color
	horizU16  [][4]uint16
	horizI16  [][4]int16
	maskHoriz []uint16
	maskF32   []float32
	slotTag   []int
	srcOffs   []int
}

// ScaleSurfaceContext 对任意像素表面执行按轴独立选核、零相位偏移的高精度可分离重采样缩放
// 入参: ctx 取消Context, src 源像素表面, dstW 目标宽度, dstH 目标高度, filter 重采样模式
// 返回: *Surface 缩放后像素表面, error 参数或取消错误
func ScaleSurfaceContext(ctx context.Context, src *Surface, dstW, dstH int, filter FilterMode) (*Surface, error) {
	return scaleSurfaceInternal(ctx, src, dstW, dstH, filter, false)
}

// ScaleSurfacePooledContext 对任意像素表面执行高精度可分离重采样缩放并输出可归还池化Surface，使用完毕可调用Release归还
// 入参: ctx 取消Context, src 源像素表面, dstW 目标宽度, dstH 目标高度, filter 重采样模式
// 返回: *Surface 池化缩放像素表面, error 参数或取消错误
func ScaleSurfacePooledContext(ctx context.Context, src *Surface, dstW, dstH int, filter FilterMode) (*Surface, error) {
	return scaleSurfaceInternal(ctx, src, dstW, dstH, filter, true)
}

// scaleSurfaceInternal 执行普通或池化表面缩放的公共实现，中途取消或出错时自动归还池化缓冲
// 入参: ctx 取消Context, src 源像素表面, dstW 目标宽度, dstH 目标高度, filter 重采样模式, pooled 是否从分档池分配输出表面
// 返回: *Surface 缩放后像素表面, error 参数或取消错误
func scaleSurfaceInternal(ctx context.Context, src *Surface, dstW, dstH int, filter FilterMode, pooled bool) (*Surface, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if src == nil || !src.valid() || dstW <= 0 || dstH <= 0 {
		return nil, ErrInvalid
	}
	var dst *Surface
	var err error
	if pooled {
		dst, err = acquireSurfaceRaw(dstW, dstH, src.Format, src.Space)
	} else {
		dst, err = NewSurface(dstW, dstH, src.Format, src.Space)
	}
	if err != nil {
		return nil, err
	}
	dst.Opaque = src.Opaque
	if src.Format == PixelGray1 {
		dst.invert1Bit = src.invert1Bit
	}
	if src.Width == dstW && src.Height == dstH {
		rowBytes, _ := surfaceRowBytes(dstW, src.Format)
		for y := range dstH {
			copy(dst.Data[y*dst.Stride:y*dst.Stride+rowBytes], src.Data[y*src.Stride:y*src.Stride+rowBytes])
		}
		return dst, nil
	}
	scaleU := float64(src.Width) / float64(dstW)
	scaleV := float64(src.Height) / float64(dstH)
	useSrc := src
	if filter == FilterAuto && src.Format == PixelRGBA8Premul && int64(src.Width)*int64(src.Height) >= 65536 && (scaleU >= 2.0 || scaleV >= 2.0) {
		useSrc, scaleU, scaleV = buildMipmapRGBA8(nil, src, scaleU, scaleV)
		if useSrc != src {
			defer useSrc.Release()
		}
		if useSrc.Width == dstW && useSrc.Height == dstH {
			rowBytes := dstW * 4
			for y := range dstH {
				copy(dst.Data[y*dst.Stride:y*dst.Stride+rowBytes], useSrc.Data[y*useSrc.Stride:y*useSrc.Stride+rowBytes])
			}
			return dst, nil
		}
	}
	boxU := filter == FilterAuto && scaleU > 1.0+1e-6
	boxV := filter == FilterAuto && scaleV > 1.0+1e-6
	baseFilter := filter
	if baseFilter == FilterAuto {
		baseFilter = FilterBilinear
	}
	planSc := imageTileScratchPool.Get().(*imageTileScratch)
	defer releaseImageTileScratch(planSc)
	xPlan := &planSc.xPlan
	yPlan := &planSc.yPlan
	buildAxisPlanInto(xPlan, 0, dstW, 0, float64(dstW), useSrc.Width, 1, 0, baseFilter, boxU, scaleU)
	buildAxisPlanInto(yPlan, 0, dstH, 0, float64(dstH), useSrc.Height, 1, 0, baseFilter, boxV, scaleV)
	if useSrc.Format == PixelRGBA8Premul && xPlan.nonNegative && yPlan.nonNegative {
		workers := min(runtime.GOMAXPROCS(0), max(1, dstH/32))
		runStripe := func(y0, y1 int) error {
			subY, ok := sliceAxisPlan(yPlan, y0, y1)
			if !ok {
				return nil
			}
			sc := imageTileScratchPool.Get().(*imageTileScratch)
			defer releaseImageTileScratch(sc)
			spanY := subY.maxSrc - subY.minSrc + 1
			slots := nextPow2(min(spanY, subY.maxSrcSpan()))
			slotMask := slots - 1
			need := slots * dstW
			if cap(sc.horizU16) < need {
				sc.horizU16 = make([][4]uint16, need)
			}
			horiz := sc.horizU16[:need]
			slotTag := sc.prepareRingSlots(slots)
			var tapRowsBuf [64][][4]uint16
			var tapWBuf [64]uint32
			var dynRows [][][4]uint16
			var dynW []uint32
			for yi, y := range subY.dst {
				if yi&31 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				yOff := subY.tapOff[yi]
				nTaps := subY.tapLen[yi]
				yEnd := yOff + nTaps
				for ti := yOff; ti < yEnd; ti++ {
					sy := subY.taps[ti].idx
					slot := (sy - subY.minSrc) & slotMask
					if slotTag[slot] != sy {
						resampleRowRGBA8FixedU16(useSrc.Data[sy*useSrc.Stride:], xPlan, horiz[slot*dstW:(slot+1)*dstW])
						slotTag[slot] = sy
					}
				}
				var tRows [][][4]uint16
				var tW []uint32
				if nTaps <= len(tapRowsBuf) {
					tRows = tapRowsBuf[:nTaps]
					tW = tapWBuf[:nTaps]
				} else {
					if cap(dynRows) < nTaps {
						dynRows = make([][][4]uint16, nTaps)
						dynW = make([]uint32, nTaps)
					}
					tRows = dynRows[:nTaps]
					tW = dynW[:nTaps]
				}
				for k := range nTaps {
					tap := subY.taps[yOff+k]
					slot := (tap.idx - subY.minSrc) & slotMask
					tRows[k] = horiz[slot*dstW : (slot+1)*dstW]
					tW[k] = uint32(tap.wi)
				}
				dRow := dst.Data[y*dst.Stride : y*dst.Stride+dstW*4]
				if useSrc.Opaque {
					writeVertFixedOpaqueRow(dRow, xPlan.dst, 0, true, tRows, tW, nTaps, dstW)
				} else {
					writeVertFixedDirectRow(dRow, tRows, tW, nTaps, dstW)
				}
			}
			return nil
		}
		if workers <= 1 {
			if err := runStripe(0, dstH); err != nil {
				dst.Release()
				return nil, err
			}
			return dst, nil
		}
		var wg sync.WaitGroup
		var errMu sync.Mutex
		var firstErr error
		wg.Add(workers)
		for wi := range workers {
			y0 := wi * dstH / workers
			y1 := (wi + 1) * dstH / workers
			go func(startY, endY int) {
				defer wg.Done()
				if serr := runStripe(startY, endY); serr != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = serr
					}
					errMu.Unlock()
				}
			}(y0, y1)
		}
		wg.Wait()
		if firstErr != nil {
			dst.Release()
			return nil, firstErr
		}
		return dst, nil
	}
	if useSrc.Format == PixelGray8 && xPlan.nonNegative && yPlan.nonNegative {
		workers := min(runtime.GOMAXPROCS(0), max(1, dstH/32))
		runGrayStripe := func(y0, y1 int) error {
			subY, ok := sliceAxisPlan(yPlan, y0, y1)
			if !ok {
				return nil
			}
			sc := imageTileScratchPool.Get().(*imageTileScratch)
			defer releaseImageTileScratch(sc)
			spanY := subY.maxSrc - subY.minSrc + 1
			slots := nextPow2(min(spanY, subY.maxSrcSpan()))
			slotMask := slots - 1
			need := slots * dstW
			if cap(sc.horizU16) < need {
				sc.horizU16 = make([][4]uint16, need)
			}
			horiz := sc.horizU16[:need]
			slotTag := sc.prepareRingSlots(slots)
			var tapRowsBuf [64][][4]uint16
			var tapWBuf [64]uint32
			var dynRows [][][4]uint16
			var dynW []uint32
			for yi, y := range subY.dst {
				if yi&31 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				yOff := subY.tapOff[yi]
				nTaps := subY.tapLen[yi]
				yEnd := yOff + nTaps
				for ti := yOff; ti < yEnd; ti++ {
					sy := subY.taps[ti].idx
					slot := (sy - subY.minSrc) & slotMask
					if slotTag[slot] != sy {
						resampleRowGray8FixedU16(useSrc.Data[sy*useSrc.Stride:], xPlan, horiz[slot*dstW:(slot+1)*dstW])
						slotTag[slot] = sy
					}
				}
				var tRows [][][4]uint16
				var tW []uint32
				if nTaps <= len(tapRowsBuf) {
					tRows = tapRowsBuf[:nTaps]
					tW = tapWBuf[:nTaps]
				} else {
					if cap(dynRows) < nTaps {
						dynRows = make([][][4]uint16, nTaps)
						dynW = make([]uint32, nTaps)
					}
					tRows = dynRows[:nTaps]
					tW = dynW[:nTaps]
				}
				for k := range nTaps {
					tap := subY.taps[yOff+k]
					slot := (tap.idx - subY.minSrc) & slotMask
					tRows[k] = horiz[slot*dstW : (slot+1)*dstW]
					tW[k] = uint32(tap.wi)
				}
				simdWriteVertFixedGray8Row(dst.Data[y*dst.Stride:y*dst.Stride+dstW], tRows, tW, nTaps, dstW)
			}
			return nil
		}
		if workers <= 1 {
			if err := runGrayStripe(0, dstH); err != nil {
				dst.Release()
				return nil, err
			}
			return dst, nil
		}
		var wg sync.WaitGroup
		var errMu sync.Mutex
		var firstErr error
		wg.Add(workers)
		for wi := range workers {
			y0 := wi * dstH / workers
			y1 := (wi + 1) * dstH / workers
			go func(startY, endY int) {
				defer wg.Done()
				if serr := runGrayStripe(startY, endY); serr != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = serr
					}
					errMu.Unlock()
				}
			}(y0, y1)
		}
		wg.Wait()
		if firstErr != nil {
			dst.Release()
			return nil, firstErr
		}
		return dst, nil
	}
	if useSrc.Format == PixelRGBA8Premul && xPlan.cubic && yPlan.cubic {
		workers := min(runtime.GOMAXPROCS(0), max(1, dstH/32))
		runCubicStripe := func(y0, y1 int) error {
			subY, ok := sliceAxisPlan(yPlan, y0, y1)
			if !ok {
				return nil
			}
			sc := imageTileScratchPool.Get().(*imageTileScratch)
			defer releaseImageTileScratch(sc)
			spanY := subY.maxSrc - subY.minSrc + 1
			slots := nextPow2(min(spanY, subY.maxSrcSpan()))
			slotMask := slots - 1
			need := slots * dstW
			if cap(sc.horizI16) < need {
				sc.horizI16 = make([][4]int16, need)
			}
			horiz := sc.horizI16[:need]
			slotTag := sc.prepareRingSlots(slots)
			for yi, y := range subY.dst {
				if yi&31 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				yOff := subY.tapOff[yi]
				var tRows [4][][4]int16
				var tW [4]int32
				for k := range 4 {
					tap := subY.taps[yOff+k]
					sy := tap.idx
					slot := (sy - subY.minSrc) & slotMask
					if slotTag[slot] != sy {
						simdResampleHorizCubicI16(useSrc.Data[sy*useSrc.Stride:], xPlan.cubicTaps[:dstW], horiz[slot*dstW:(slot+1)*dstW], dstW)
						slotTag[slot] = sy
					}
					tRows[k] = horiz[slot*dstW : (slot+1)*dstW]
					tW[k] = tap.wi
				}
				dRow := dst.Data[y*dst.Stride : y*dst.Stride+dstW*4]
				simdWriteVertCubicI16Row(dRow, tRows, tW, dstW, useSrc.Opaque)
			}
			return nil
		}
		if workers <= 1 {
			if err := runCubicStripe(0, dstH); err != nil {
				dst.Release()
				return nil, err
			}
			return dst, nil
		}
		var wg sync.WaitGroup
		var errMu sync.Mutex
		var firstErr error
		wg.Add(workers)
		for wi := range workers {
			y0 := wi * dstH / workers
			y1 := (wi + 1) * dstH / workers
			go func(startY, endY int) {
				defer wg.Done()
				if serr := runCubicStripe(startY, endY); serr != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = serr
					}
					errMu.Unlock()
				}
			}(y0, y1)
		}
		wg.Wait()
		if firstErr != nil {
			dst.Release()
			return nil, firstErr
		}
		return dst, nil
	}
	if pooled && dst.Format == PixelGray1 {
		clear(dst.Data)
	}
	clampCubic := !boxU && !boxV && baseFilter == FilterBicubic
	sc := imageTileScratchPool.Get().(*imageTileScratch)
	defer releaseImageTileScratch(sc)
	spanY := yPlan.maxSrc - yPlan.minSrc + 1
	slots := nextPow2(min(spanY, yPlan.maxSrcSpan()))
	slotMask := slots - 1
	need := slots * dstW
	if cap(sc.horiz) < need {
		sc.horiz = make([]Color, need)
	}
	horiz := sc.horiz[:need]
	slotTag := sc.prepareRingSlots(slots)
	for yi, y := range yPlan.dst {
		if yi&31 == 0 {
			if err := ctx.Err(); err != nil {
				dst.Release()
				return nil, err
			}
		}
		yOff := yPlan.tapOff[yi]
		yEnd := yOff + yPlan.tapLen[yi]
		for ti := yOff; ti < yEnd; ti++ {
			sy := yPlan.taps[ti].idx
			slot := (sy - yPlan.minSrc) & slotMask
			if slotTag[slot] != sy {
				hRow := horiz[slot*dstW : (slot+1)*dstW]
				for xi := range dstW {
					off := xPlan.tapOff[xi]
					end := off + xPlan.tapLen[xi]
					var r, g, b, a float32
					for xti := off; xti < end; xti++ {
						tap := xPlan.taps[xti]
						p := useSrc.PixelPremulAt(tap.idx, sy)
						w := tap.w
						r += p.R * w
						g += p.G * w
						b += p.B * w
						a += p.A * w
					}
					hRow[xi] = Color{R: r, G: g, B: b, A: a}
				}
				slotTag[slot] = sy
			}
		}
		for xi := range dstW {
			var pm Color
			for ti := yOff; ti < yEnd; ti++ {
				tap := yPlan.taps[ti]
				slot := (tap.idx - yPlan.minSrc) & slotMask
				p := horiz[slot*dstW+xi]
				w := tap.w
				pm.R += p.R * w
				pm.G += p.G * w
				pm.B += p.B * w
				pm.A += p.A * w
			}
			if clampCubic {
				pm.A = clampUnit32(pm.A)
				pm.R = min(max(pm.R, 0), pm.A)
				pm.G = min(max(pm.G, 0), pm.A)
				pm.B = min(max(pm.B, 0), pm.A)
			}
			dst.setPixelPremulRaw(xi, y, pm)
		}
	}
	return dst, nil
}

// extractImageRowRGBA8 按行将常见标准库image.Image直接解包或预乘写入目标RGBA8行缓冲，消除整帧中间拷贝
// 入参: src 源图像, bounds 源图像边界, sy 相对行索引[0..H-1], dst 目标RGBA8行缓冲(长度>=W*4)
func extractImageRowRGBA8(src image.Image, bounds image.Rectangle, sy int, dst []byte) {
	w := bounds.Dx()
	y := bounds.Min.Y + sy
	switch img := src.(type) {
	case *image.RGBA:
		off := img.PixOffset(bounds.Min.X, y)
		copy(dst[:w*4], img.Pix[off:off+w*4])
	case *image.NRGBA:
		off := img.PixOffset(bounds.Min.X, y)
		simdPremulNRGBA8Row(dst[:w*4], img.Pix[off:off+w*4], w)
	case *image.Gray:
		off := img.PixOffset(bounds.Min.X, y)
		simdUnpackGray8ToRGBA8(dst[:w*4], img.Pix[off:off+w], w)
	case *image.YCbCr:
		yOff := img.YOffset(bounds.Min.X, y)
		cOff := img.COffset(bounds.Min.X, y)
		yRow := img.Y[yOff : yOff+w]
		switch img.SubsampleRatio {
		case image.YCbCrSubsampleRatio444, image.YCbCrSubsampleRatio440:
			simdYCbCr444RowToRGBA(dst[:w*4], yRow, img.Cb[cOff:cOff+w], img.Cr[cOff:cOff+w], w)
		case image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio420:
			if bounds.Min.X&1 == 0 {
				pairs := w >> 1
				if pairs > 0 {
					simdYCbCr42xRowToRGBA(dst[:pairs*8], yRow[:pairs*2], img.Cb[cOff:cOff+pairs], img.Cr[cOff:cOff+pairs], pairs)
				}
				if w&1 != 0 {
					x := w - 1
					r, g, b := color.YCbCrToRGB(yRow[x], img.Cb[cOff+pairs], img.Cr[cOff+pairs])
					o := x * 4
					dst[o], dst[o+1], dst[o+2], dst[o+3] = r, g, b, 255
				}
				return
			}
			for x := range w {
				ci := img.COffset(bounds.Min.X+x, y)
				r, g, b := color.YCbCrToRGB(yRow[x], img.Cb[ci], img.Cr[ci])
				o := x * 4
				dst[o], dst[o+1], dst[o+2], dst[o+3] = r, g, b, 255
			}
		default:
			for x := range w {
				ci := img.COffset(bounds.Min.X+x, y)
				r, g, b := color.YCbCrToRGB(yRow[x], img.Cb[ci], img.Cr[ci])
				o := x * 4
				dst[o], dst[o+1], dst[o+2], dst[o+3] = r, g, b, 255
			}
		}
	default:
		minX := bounds.Min.X
		for x := range w {
			r, g, b, a := src.At(minX+x, y).RGBA()
			o := x * 4
			dst[o], dst[o+1], dst[o+2], dst[o+3] = uint8(r>>8), uint8(g>>8), uint8(b>>8), uint8(a>>8)
		}
	}
}

// ResizeImageContext 将任意标准库image.Image高精度零相位偏移缩放为*image.RGBA并响应Context取消（行直写零整帧源图拷贝）
// 入参: ctx 取消Context, src 源图像, dstW 目标宽度, dstH 目标高度, filter 重采样模式
// 返回: *image.RGBA 缩放结果图像, error 参数或取消错误
func ResizeImageContext(ctx context.Context, src image.Image, dstW, dstH int, filter FilterMode) (*image.RGBA, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if src == nil || dstW <= 0 || dstH <= 0 {
		return nil, ErrInvalid
	}
	bounds := src.Bounds()
	srcW, srcH := bounds.Dx(), bounds.Dy()
	if srcW <= 0 || srcH <= 0 {
		return nil, ErrInvalid
	}
	if rgba, ok := src.(*image.RGBA); ok {
		off := rgba.PixOffset(bounds.Min.X, bounds.Min.Y)
		need := (srcH-1)*rgba.Stride + srcW*4
		if off >= 0 && rgba.Stride >= srcW*4 && off+need <= len(rgba.Pix) {
			view := &Surface{
				Width:  srcW,
				Height: srcH,
				Stride: rgba.Stride,
				Format: PixelRGBA8Premul,
				Space:  SRGB(),
				Data:   rgba.Pix[off : off+need],
			}
			scaled, err := ScaleSurfaceContext(ctx, view, dstW, dstH, filter)
			if err != nil {
				return nil, err
			}
			return &image.RGBA{
				Pix:    scaled.Data,
				Stride: scaled.Stride,
				Rect:   image.Rect(0, 0, dstW, dstH),
			}, nil
		}
	}
	if srcW == dstW && srcH == dstH {
		out := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
		for y := range dstH {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			extractImageRowRGBA8(src, bounds, y, out.Pix[y*out.Stride:])
		}
		return out, nil
	}
	scaleU := float64(srcW) / float64(dstW)
	scaleV := float64(srcH) / float64(dstH)
	needMipmap := filter == FilterAuto && int64(srcW)*int64(srcH) >= 65536 && (scaleU >= 2.0 || scaleV >= 2.0)
	if !needMipmap {
		boxU := filter == FilterAuto && scaleU > 1.0+1e-6
		boxV := filter == FilterAuto && scaleV > 1.0+1e-6
		baseFilter := filter
		if baseFilter == FilterAuto {
			baseFilter = FilterBilinear
		}
		planSc := imageTileScratchPool.Get().(*imageTileScratch)
		defer releaseImageTileScratch(planSc)
		xPlan := &planSc.xPlan
		yPlan := &planSc.yPlan
		buildAxisPlanInto(xPlan, 0, dstW, 0, float64(dstW), srcW, 1, 0, baseFilter, boxU, scaleU)
		buildAxisPlanInto(yPlan, 0, dstH, 0, float64(dstH), srcH, 1, 0, baseFilter, boxV, scaleV)
		if xPlan.nonNegative && yPlan.nonNegative {
			out := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
			srcOpaque := false
			switch src.(type) {
			case *image.Gray, *image.YCbCr:
				srcOpaque = true
			}
			workers := min(runtime.GOMAXPROCS(0), max(1, dstH/32))
			runStripe := func(y0, y1 int) error {
				subY, ok := sliceAxisPlan(yPlan, y0, y1)
				if !ok {
					return nil
				}
				sc := imageTileScratchPool.Get().(*imageTileScratch)
				defer releaseImageTileScratch(sc)
				spanY := subY.maxSrc - subY.minSrc + 1
				slots := nextPow2(min(spanY, subY.maxSrcSpan()))
				slotMask := slots - 1
				need := slots * dstW
				if cap(sc.horizU16) < need {
					sc.horizU16 = make([][4]uint16, need)
				}
				horiz := sc.horizU16[:need]
				slotTag := sc.prepareRingSlots(slots)
				rowBuf := make([]byte, srcW*4)
				var tapRowsBuf [64][][4]uint16
				var tapWBuf [64]uint32
				var dynRows [][][4]uint16
				var dynW []uint32
				for yi, y := range subY.dst {
					if yi&31 == 0 {
						if err := ctx.Err(); err != nil {
							return err
						}
					}
					yOff := subY.tapOff[yi]
					nTaps := subY.tapLen[yi]
					yEnd := yOff + nTaps
					for ti := yOff; ti < yEnd; ti++ {
						sy := subY.taps[ti].idx
						slot := (sy - subY.minSrc) & slotMask
						if slotTag[slot] != sy {
							extractImageRowRGBA8(src, bounds, sy, rowBuf)
							resampleRowRGBA8FixedU16(rowBuf, xPlan, horiz[slot*dstW:(slot+1)*dstW])
							slotTag[slot] = sy
						}
					}
					var tRows [][][4]uint16
					var tW []uint32
					if nTaps <= len(tapRowsBuf) {
						tRows = tapRowsBuf[:nTaps]
						tW = tapWBuf[:nTaps]
					} else {
						if cap(dynRows) < nTaps {
							dynRows = make([][][4]uint16, nTaps)
							dynW = make([]uint32, nTaps)
						}
						tRows = dynRows[:nTaps]
						tW = dynW[:nTaps]
					}
					for k := range nTaps {
						tap := subY.taps[yOff+k]
						slot := (tap.idx - subY.minSrc) & slotMask
						tRows[k] = horiz[slot*dstW : (slot+1)*dstW]
						tW[k] = uint32(tap.wi)
					}
					dRow := out.Pix[y*out.Stride : y*out.Stride+dstW*4]
					if srcOpaque {
						writeVertFixedOpaqueRow(dRow, xPlan.dst, 0, true, tRows, tW, nTaps, dstW)
					} else {
						writeVertFixedDirectRow(dRow, tRows, tW, nTaps, dstW)
					}
				}
				return nil
			}
			if workers <= 1 {
				if err := runStripe(0, dstH); err != nil {
					return nil, err
				}
				return out, nil
			}
			var wg sync.WaitGroup
			var errMu sync.Mutex
			var firstErr error
			wg.Add(workers)
			for wi := range workers {
				y0 := wi * dstH / workers
				y1 := (wi + 1) * dstH / workers
				go func(startY, endY int) {
					defer wg.Done()
					if serr := runStripe(startY, endY); serr != nil {
						errMu.Lock()
						if firstErr == nil {
							firstErr = serr
						}
						errMu.Unlock()
					}
				}(y0, y1)
			}
			wg.Wait()
			if firstErr != nil {
				return nil, firstErr
			}
			return out, nil
		}
	}
	surf, err := SurfaceFromImagePooledContext(ctx, src, SRGB())
	if err != nil {
		return nil, err
	}
	defer surf.Release()
	scaled, err := ScaleSurfaceContext(ctx, surf, dstW, dstH, filter)
	if err != nil {
		return nil, err
	}
	if scaled.Format == PixelRGBA8Premul {
		return &image.RGBA{
			Pix:    scaled.Data,
			Stride: scaled.Stride,
			Rect:   image.Rect(0, 0, dstW, dstH),
		}, nil
	}
	out := image.NewRGBA(image.Rect(0, 0, dstW, dstH))
	for y := range dstH {
		for x := range dstW {
			out.SetRGBA(x, y, scaled.RGBA8At(x, y))
		}
	}
	return out, nil
}

// trimAxisPlan 超出池化上限时释放一维采样计划的底层切片避免RSS驻留
// 入参: p 一维采样计划指针
func trimAxisPlan(p *axisPlan) {
	if cap(p.dst) > maxPooledPlanDst {
		p.dst = nil
	} else {
		p.dst = p.dst[:0]
	}
	if cap(p.tapOff) > maxPooledPlanDst {
		p.tapOff = nil
	} else {
		p.tapOff = p.tapOff[:0]
	}
	if cap(p.tapLen) > maxPooledPlanDst {
		p.tapLen = nil
	} else {
		p.tapLen = p.tapLen[:0]
	}
	if cap(p.taps) > maxPooledPlanTap {
		p.taps = nil
	} else {
		p.taps = p.taps[:0]
	}
	if cap(p.bilinearTaps) > maxPooledPlanDst {
		p.bilinearTaps = nil
	} else {
		p.bilinearTaps = p.bilinearTaps[:0]
	}
	if cap(p.cubicTaps) > maxPooledPlanDst {
		p.cubicTaps = nil
	} else {
		p.cubicTaps = p.cubicTaps[:0]
	}
}

// releaseImageTileScratch 按总容量512KB上限截断超大行缓存与采样计划切片后归还瓦片图像重采样缓冲
// 入参: sc 待归还的瓦片重采样缓冲
func releaseImageTileScratch(sc *imageTileScratch) {
	trimAxisPlan(&sc.xPlan)
	trimAxisPlan(&sc.yPlan)
	if cap(sc.horiz) > 8192 {
		sc.horiz = nil
	}
	if cap(sc.horizU16) > 16384 {
		sc.horizU16 = nil
	}
	if cap(sc.horizI16) > 16384 {
		sc.horizI16 = nil
	}
	if cap(sc.maskHoriz) > 32768 {
		sc.maskHoriz = nil
	}
	if cap(sc.maskF32) > 16384 {
		sc.maskF32 = nil
	}
	if cap(sc.slotTag) > 2048 {
		sc.slotTag = nil
	}
	if cap(sc.srcOffs) > 8192 {
		sc.srcOffs = nil
	}
	total := cap(sc.horiz)*16 + cap(sc.horizU16)*8 + cap(sc.horizI16)*8 + cap(sc.maskHoriz)*2 + cap(sc.maskF32)*4 + cap(sc.slotTag)*8 + cap(sc.srcOffs)*8
	if total > maxImageTileScratchBytes {
		sc.horiz = nil
		sc.horizU16 = nil
		sc.horizI16 = nil
		sc.maskHoriz = nil
		sc.maskF32 = nil
		sc.srcOffs = nil
	}
	imageTileScratchPool.Put(sc)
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

// mipmapRowOddXRGBA8 对奇数宽(2*dstW+1)的RGBA8行执行零相位偏移3-tap精确面积加权无除法SIMD水平降采
// 入参: dst 目标RGBA8行(长度>=dstW*4), src 源RGBA8行(长度>=(2*dstW+1)*4), srcW 源宽, dstW 目标宽
func mipmapRowOddXRGBA8(dst, src []byte, srcW, dstW int) {
	simdMipmapOddXRGBA8(dst, src, srcW, dstW)
}

// mipmapRowOddYRGBA8 对奇数高(2*dstH+1)的三行RGBA8执行零相位偏移3-tap精确面积加权无除法SIMD垂直降采
// 入参: dst 目标行, r0/r1/r2 连续三行源数据, dstW 像素宽, w0/w1/w2 权重, den 总权重分母
func mipmapRowOddYRGBA8(dst, r0, r1, r2 []byte, dstW int, w0, w1, w2, den uint32) {
	simdMipmapOddYRGBA8(dst, r0, r1, r2, dstW, w0, w1, w2, den)
}

// buildMipmapRGBA8 对高倍缩小(scale>=2)的任意奇偶尺寸RGBA8表面构建零相位偏移精确面积池化mipmap
// 入参: ctx 可选取消Context, src 源RGBA8表面, scaleU 源X轴缩小倍率, scaleV 源Y轴缩小倍率
// 返回: *Surface 降采后表面（无需降采时返回src，否则为池化表面需调用方按需Release）, float64 新X倍率, float64 新Y倍率
func buildMipmapRGBA8(ctx context.Context, src *Surface, scaleU, scaleV float64) (*Surface, float64, float64) {
	cur := src
	su, sv := scaleU, scaleV
	var tmpBuf []byte
	for (su >= 2.0 && cur.Width >= 4) || (sv >= 2.0 && cur.Height >= 4) {
		if ctx != nil && ctx.Err() != nil {
			break
		}
		doX := su >= 2.0 && cur.Width >= 4
		doY := sv >= 2.0 && cur.Height >= 4
		nw, nh := cur.Width, cur.Height
		if doX {
			nw >>= 1
		}
		if doY {
			nh >>= 1
		}
		if _, ok := checkedSurfaceMemBytes(nw, nh, PixelRGBA8Premul); !ok {
			break
		}
		next, err := acquireSurfaceRaw(nw, nh, PixelRGBA8Premul, cur.Space)
		if err != nil {
			break
		}
		oddX := doX && cur.Width&1 != 0
		oddY := doY && cur.Height&1 != 0
		if doX {
			su *= float64(nw) / float64(cur.Width)
		}
		if doY {
			sv *= float64(nh) / float64(cur.Height)
		}
		next.Opaque = cur.Opaque
		if doX && doY {
			if !oddX && !oddY {
				for y := range nh {
					simdMipmap2x2RGBA8(next.Data[y*next.Stride:], cur.Data[(y*2)*cur.Stride:], cur.Data[(y*2+1)*cur.Stride:], nw)
				}
			} else if !oddY {
				rowBytes := nw * 4
				if cap(tmpBuf) < rowBytes*2 {
					tmpBuf = make([]byte, rowBytes*2)
				}
				t0, t1 := tmpBuf[:rowBytes], tmpBuf[rowBytes:rowBytes*2]
				for y := range nh {
					mipmapRowOddXRGBA8(t0, cur.Data[(y*2)*cur.Stride:], cur.Width, nw)
					mipmapRowOddXRGBA8(t1, cur.Data[(y*2+1)*cur.Stride:], cur.Width, nw)
					simdMipmap1x2RGBA8(next.Data[y*next.Stride:], t0, t1, nw)
				}
			} else {
				rowBytes := nw * 4
				if cap(tmpBuf) < rowBytes*3 {
					tmpBuf = make([]byte, rowBytes*3)
				}
				t0, t1, t2 := tmpBuf[:rowBytes], tmpBuf[rowBytes:rowBytes*2], tmpBuf[rowBytes*2:rowBytes*3]
				shrinkX := func(dstRow, srcRow []byte) {
					if oddX {
						mipmapRowOddXRGBA8(dstRow, srcRow, cur.Width, nw)
					} else {
						simdMipmap2x1RGBA8(dstRow, srcRow, nw)
					}
				}
				denY := uint32(cur.Height)
				w1Y := uint32(nh)
				shrinkX(t0, cur.Data[0:])
				for y := range nh {
					shrinkX(t1, cur.Data[(y*2+1)*cur.Stride:])
					shrinkX(t2, cur.Data[(y*2+2)*cur.Stride:])
					mipmapRowOddYRGBA8(next.Data[y*next.Stride:], t0, t1, t2, nw, uint32(nh-y), w1Y, uint32(y+1), denY)
					t0, t2 = t2, t0
				}
			}
		} else if doX {
			if !oddX {
				for y := range nh {
					simdMipmap2x1RGBA8(next.Data[y*next.Stride:], cur.Data[y*cur.Stride:], nw)
				}
			} else {
				for y := range nh {
					mipmapRowOddXRGBA8(next.Data[y*next.Stride:], cur.Data[y*cur.Stride:], cur.Width, nw)
				}
			}
		} else {
			if !oddY {
				for y := range nh {
					simdMipmap1x2RGBA8(next.Data[y*next.Stride:], cur.Data[(y*2)*cur.Stride:], cur.Data[(y*2+1)*cur.Stride:], nw)
				}
			} else {
				denY := uint32(cur.Height)
				w1Y := uint32(nh)
				for y := range nh {
					mipmapRowOddYRGBA8(next.Data[y*next.Stride:], cur.Data[(y*2)*cur.Stride:], cur.Data[(y*2+1)*cur.Stride:], cur.Data[(y*2+2)*cur.Stride:], nw, uint32(nh-y), w1Y, uint32(y+1), denY)
				}
			}
		}
		if cur != src {
			cur.Release()
		}
		cur = next
	}
	return cur, su, sv
}

// compileAxisAlignedImagePlan 在帧级预编译轴对齐图像的全图采样计划、按轴独立选核、可选2x mipmap与1:1对齐标记
// 入参: ctx 可选取消Context, img 图像冷数据, hasInv 逆矩阵是否有效, pxBounds 像素包围盒, region 帧渲染视口矩形
// 返回: *compiledImagePlan 预编译计划（非轴对齐或完全裁剪在外时返回nil）
func compileAxisAlignedImagePlan(ctx context.Context, img *compiledImageData, hasInv bool, pxBounds, region image.Rectangle) *compiledImagePlan {
	if !hasInv || img == nil || img.surface == nil || !img.invMatrix.IsAffine() {
		return nil
	}
	inv := img.invMatrix
	axis0 := math.Abs(inv[1]) <= 1e-12 && math.Abs(inv[3]) <= 1e-12
	axis90 := !axis0 && math.Abs(inv[0]) <= 1e-12 && math.Abs(inv[4]) <= 1e-12
	if !axis0 && !axis90 {
		return nil
	}
	src := img.surface
	dstW, dstH := img.dstRect.Width(), img.dstRect.Height()
	if src.Width <= 0 || src.Height <= 0 || dstW <= 0 || dstH <= 0 {
		return nil
	}
	clipped := pxBounds.Intersect(region)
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
	filter := img.filter
	useSrc := src
	if filter == FilterAuto && src.Format == PixelRGBA8Premul && int64(src.Width)*int64(src.Height) >= 65536 && int64(clipped.Dx())*int64(clipped.Dy()) >= 1024 && (scaleU >= 2.0 || scaleV >= 2.0) {
		useSrc, scaleU, scaleV = buildMipmapRGBA8(ctx, src, scaleU, scaleV)
		sxToPix = float64(useSrc.Width) / dstW
		syToPix = float64(useSrc.Height) / dstH
	}
	boxU := filter == FilterAuto && scaleU > 1.0+1e-6
	boxV := filter == FilterAuto && scaleV > 1.0+1e-6
	baseFilter := filter
	if baseFilter == FilterAuto {
		baseFilter = FilterBilinear
	}
	plan := compiledImagePlanPool.Get().(*compiledImagePlan)
	plan.axis0 = axis0
	plan.axis90 = axis90
	plan.boxX = false
	plan.boxY = false
	plan.filter = baseFilter
	plan.copy11 = false
	plan.offX = 0
	plan.offY = 0
	plan.src = useSrc
	plan.ownedSrc = useSrc != src
	if axis0 {
		plan.boxX, plan.boxY = boxU, boxV
		buildAxisPlanInto(&plan.xPlan, clipped.Min.X, clipped.Max.X, img.dstRect.Min.X, dstW, useSrc.Width, inv[0], inv[2], baseFilter, boxU, scaleU)
		if len(plan.xPlan.dst) == 0 {
			plan.release()
			return nil
		}
		buildAxisPlanInto(&plan.yPlan, clipped.Min.Y, clipped.Max.Y, img.dstRect.Min.Y, dstH, useSrc.Height, inv[4], inv[5], baseFilter, boxV, scaleV)
		if len(plan.yPlan.dst) == 0 {
			plan.release()
			return nil
		}
		if !boxU && !boxV && useSrc == src && inv[0] > 0 && inv[4] > 0 && math.Abs(inv[0]*sxToPix-1) <= 1e-9 && math.Abs(inv[4]*syToPix-1) <= 1e-9 {
			xd, yd := plan.xPlan.dst, plan.yPlan.dst
			nx, ny := len(xd), len(yd)
			if xd[nx-1]-xd[0]+1 == nx && yd[ny-1]-yd[0]+1 == ny {
				u0 := (inv[0]*(float64(xd[0])+0.5)+inv[2]-img.dstRect.Min.X)*sxToPix - 0.5
				offX := int(math.Round(u0)) - xd[0]
				uLast := (inv[0]*(float64(xd[nx-1])+0.5)+inv[2]-img.dstRect.Min.X)*sxToPix - 0.5
				v0 := (inv[4]*(float64(yd[0])+0.5)+inv[5]-img.dstRect.Min.Y)*syToPix - 0.5
				offY := int(math.Round(v0)) - yd[0]
				vLast := (inv[4]*(float64(yd[ny-1])+0.5)+inv[5]-img.dstRect.Min.Y)*syToPix - 0.5
				if math.Abs(u0-float64(xd[0]+offX)) <= 1e-6 && math.Abs(uLast-float64(xd[nx-1]+offX)) <= 1e-6 &&
					math.Abs(v0-float64(yd[0]+offY)) <= 1e-6 && math.Abs(vLast-float64(yd[ny-1]+offY)) <= 1e-6 &&
					xd[0]+offX >= 0 && xd[nx-1]+offX < useSrc.Width && yd[0]+offY >= 0 && yd[ny-1]+offY < useSrc.Height {
					plan.copy11 = true
					plan.offX = offX
					plan.offY = offY
				}
			}
		}
	} else {
		plan.boxX, plan.boxY = boxV, boxU
		buildAxisPlanInto(&plan.yPlan, clipped.Min.Y, clipped.Max.Y, img.dstRect.Min.X, dstW, useSrc.Width, inv[1], inv[2], baseFilter, boxU, scaleU)
		if len(plan.yPlan.dst) == 0 {
			plan.release()
			return nil
		}
		buildAxisPlanInto(&plan.xPlan, clipped.Min.X, clipped.Max.X, img.dstRect.Min.Y, dstH, useSrc.Height, inv[3], inv[5], baseFilter, boxV, scaleV)
		if len(plan.xPlan.dst) == 0 {
			plan.release()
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
		dst:         dst[s:e],
		tapOff:      full.tapOff[s:e],
		tapLen:      full.tapLen[s:e],
		taps:        full.taps,
		nonNegative: full.nonNegative,
		bilinear:    full.bilinear,
		cubic:       full.cubic,
		nearest:     full.nearest,
	}
	if len(full.bilinearTaps) == n {
		sub.bilinearTaps = full.bilinearTaps[s:e]
	}
	if len(full.cubicTaps) == n {
		sub.cubicTaps = full.cubicTaps[s:e]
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

// sampleSurfacePremul 按指定重采样与延展模式在浮点图像坐标(u,v)处采样预乘颜色，FilterAuto下按X/Y轴独立选核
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
		if scaleX > 1.0+1e-6 || scaleY > 1.0+1e-6 {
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

// build1DExactTaps 计算单轴在坐标u处的精确连续区域积分（scale>1）或双线性（scale<=1）一维采样权重表
// 入参: u 连续源坐标, scale 降采倍率, srcLen 源轴长度, spread 延展模式, dstIdx 索引输出数组, dstW 权重输出数组
// 返回: int 有效采样点数
func build1DExactTaps(u, scale float64, srcLen int, spread SpreadMode, dstIdx *[36]int, dstW *[36]float32) int {
	if scale <= 1.0+1e-6 {
		f := u - 0.5
		i0 := int(math.Floor(f))
		t := float32(f - float64(i0))
		dstIdx[0], dstW[0] = i0, 1-t
		dstIdx[1], dstW[1] = i0+1, t
		return 2
	}
	h := min(scale*0.5, 16.0)
	var lo, hi float64
	var i0, i1 int
	if spread == SpreadRepeat && srcLen > 0 && h >= float64(srcLen)*0.5 {
		lo, hi = 0, float64(srcLen)
		i0, i1 = 0, srcLen-1
	} else {
		lo, hi = u-h, u+h
		i0 = int(math.Floor(lo))
		i1 = int(math.Ceil(hi)) - 1
		if i1 < i0 {
			i1 = i0
		}
	}
	step := max(1, (i1-i0+len(dstIdx))/len(dstIdx))
	n := 0
	var total float64
	for i := i0; i <= i1 && n < len(dstIdx); i += step {
		cellEnd := float64(min(i+step, i1+1))
		ov := min(hi, cellEnd) - max(lo, float64(i))
		if ov <= 0 {
			continue
		}
		dstIdx[n] = i
		dstW[n] = float32(ov)
		total += ov
		n++
	}
	if n == 0 || total <= 0 {
		dstIdx[0] = int(math.Floor(u))
		dstW[0] = 1
		return 1
	}
	inv := float32(1.0 / total)
	for k := range n {
		dstW[k] *= inv
	}
	return n
}

// sampleBoxAreaPremul 对单轴或双轴缩小图像执行零相位偏移的精确连续区域积分降采样
// 入参: s 源表面, u 中心X, v 中心Y, scaleX 水平覆盖宽度, scaleY 垂直覆盖高度, spread 延展模式
// 返回: Color 预乘精确积分颜色
func sampleBoxAreaPremul(s *Surface, u, v, scaleX, scaleY float64, spread SpreadMode) Color {
	var ixBuf, iyBuf [36]int
	var wxBuf, wyBuf [36]float32
	nx := build1DExactTaps(u, scaleX, s.Width, spread, &ixBuf, &wxBuf)
	ny := build1DExactTaps(v, scaleY, s.Height, spread, &iyBuf, &wyBuf)
	if s.Format == PixelRGBA8Premul && spread == SpreadPad {
		wMax, hMax := s.Width-1, s.Height-1
		var cxBuf [36]int
		for i := range nx {
			cxBuf[i] = min(max(ixBuf[i], 0), wMax) * 4
		}
		var r, g, b, a float32
		for j := range ny {
			iy := min(max(iyBuf[j], 0), hMax)
			row := s.Data[iy*s.Stride:]
			var rr, rg, rb, ra float32
			for i := range nx {
				o := cxBuf[i]
				wx := wxBuf[i]
				rr += float32(row[o]) * wx
				rg += float32(row[o+1]) * wx
				rb += float32(row[o+2]) * wx
				ra += float32(row[o+3]) * wx
			}
			wy := wyBuf[j]
			r += rr * wy
			g += rg * wy
			b += rb * wy
			a += ra * wy
		}
		const inv255 = float32(1.0 / 255.0)
		return Color{R: r * inv255, G: g * inv255, B: b * inv255, A: a * inv255}
	}
	var out Color
	for j := range ny {
		var row Color
		for i := range nx {
			p := fetchPixelSpread(s, ixBuf[i], iyBuf[j], spread)
			wx := wxBuf[i]
			row.R += p.R * wx
			row.G += p.G * wx
			row.B += p.B * wx
			row.A += p.A * wx
		}
		wy := wyBuf[j]
		out.R += row.R * wy
		out.G += row.G * wy
		out.B += row.B * wy
		out.A += row.A * wy
	}
	return out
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

// quantizeTapWeights 将[off,end)区间内浮点权重精确量化为和严格等于fixedWeightScale(16384)的14位定点权重
// 入参: taps 采样点切片, off 起始偏移, end 结束偏移
func quantizeTapWeights(taps []axisTap, off, end int) {
	if off >= end {
		return
	}
	sum := int32(0)
	maxIdx := off
	maxAbs := float32(-1)
	for i := off; i < end; i++ {
		wf := float64(taps[i].w) * fixedWeightScale
		wi := int32(math.Round(wf))
		taps[i].wi = wi
		sum += wi
		aw := abs32(taps[i].w)
		if aw > maxAbs {
			maxAbs = aw
			maxIdx = i
		}
	}
	taps[maxIdx].wi += fixedWeightScale - sum
}

// buildAxisPlanInto 预计算一维零相位偏移重采样权重表（含14位定点权重）并复用目标plan切片
// 入参: plan 目标计划指针, dstMin 目标起始像素, dstMax 目标结束像素, dstOrigin 逻辑矩形起点, dstSpan 逻辑矩形跨度, srcLen 源轴长度, invScale 逆矩阵缩放分量, invTrans 逆矩阵平移分量, filter 重采样模式, boxArea 是否启用精确区域积分降采, scale 降采倍率
func buildAxisPlanInto(plan *axisPlan, dstMin, dstMax int, dstOrigin, dstSpan float64, srcLen int, invScale, invTrans float64, filter FilterMode, boxArea bool, scale float64) {
	plan.dst = plan.dst[:0]
	plan.tapOff = plan.tapOff[:0]
	plan.tapLen = plan.tapLen[:0]
	plan.taps = plan.taps[:0]
	plan.bilinearTaps = plan.bilinearTaps[:0]
	plan.cubicTaps = plan.cubicTaps[:0]
	plan.minSrc = srcLen
	plan.maxSrc = -1
	plan.nonNegative = boxArea || filter != FilterBicubic
	plan.bilinear = !boxArea && (filter == FilterBilinear || filter == FilterAuto)
	plan.cubic = !boxArea && filter == FilterBicubic
	plan.nearest = !boxArea && filter == FilterNearest
	count := dstMax - dstMin
	if count <= 0 || srcLen <= 0 || dstSpan <= 0 {
		return
	}
	if cap(plan.dst) < count {
		plan.dst = make([]int, 0, count)
	}
	if cap(plan.tapOff) < count {
		plan.tapOff = make([]int, 0, count)
	}
	if cap(plan.tapLen) < count {
		plan.tapLen = make([]int, 0, count)
	}
	if plan.bilinear && cap(plan.bilinearTaps) < count {
		plan.bilinearTaps = make([]horizBilinearTap, 0, count)
	}
	if plan.cubic && cap(plan.cubicTaps) < count {
		plan.cubicTaps = make([]horizCubicTap, 0, count)
	}
	estTaps := count * 2
	if boxArea {
		sCap := float64(srcLen)
		if scale > 0 && scale < sCap {
			sCap = scale
		}
		perDst := min(srcLen, int(math.Ceil(sCap))) + 2
		if perDst < 2 {
			perDst = 2
		}
		if count <= math.MaxInt/perDst && int64(count)*int64(perDst) <= 1<<24 {
			estTaps = count * perDst
		} else {
			estTaps = min(count, 1<<20)
		}
	} else if filter == FilterNearest {
		estTaps = count
	} else if filter == FilterBicubic {
		if count <= math.MaxInt/4 && int64(count)*4 <= 1<<24 {
			estTaps = count * 4
		} else {
			estTaps = min(count, 1<<20)
		}
	} else if count > math.MaxInt/2 || int64(count)*2 > 1<<24 {
		estTaps = min(count, 1<<20)
	}
	if cap(plan.taps) < estTaps {
		plan.taps = make([]axisTap, 0, estTaps)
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
	pushTap := func(off, i int, w float32) {
		ci := clampSrc(i)
		if ci < plan.minSrc {
			plan.minSrc = ci
		}
		if ci > plan.maxSrc {
			plan.maxSrc = ci
		}
		if boxArea {
			if n := len(plan.taps); n > off && plan.taps[n-1].idx == ci {
				plan.taps[n-1].w += w
				return
			}
		}
		plan.taps = append(plan.taps, axisTap{idx: ci, w: w})
	}
	dstEnd := dstOrigin + dstSpan
	srcLenF := float64(srcLen)
	for d := dstMin; d < dstMax; d++ {
		lp := invScale*(float64(d)+0.5) + invTrans
		if lp < dstOrigin || lp > dstEnd {
			continue
		}
		u := (lp - dstOrigin) * toPix
		off := len(plan.taps)
		if boxArea {
			h := scale * 0.5
			lo, hi := u-h, u+h
			if hi > lo {
				invL := 1.0 / (hi - lo)
				if lo < 0 {
					if ov := min(hi, 0.0) - lo; ov > 0 {
						pushTap(off, 0, float32(ov*invL))
					}
				}
				inLo := max(lo, 0.0)
				inHi := min(hi, srcLenF)
				if inLo < inHi {
					start := max(int(math.Floor(inLo)), 0)
					end := min(int(math.Ceil(inHi))-1, srcLen-1)
					for i := start; i <= end; i++ {
						ov := min(inHi, float64(i+1)) - max(inLo, float64(i))
						if ov > 0 {
							pushTap(off, i, float32(ov*invL))
						}
					}
				}
				if hi > srcLenF {
					if ov := hi - max(lo, srcLenF); ov > 0 {
						pushTap(off, srcLen-1, float32(ov*invL))
					}
				}
			}
			if len(plan.taps) == off {
				var fi int
				if u <= 0 {
					fi = 0
				} else if u >= srcLenF {
					fi = srcLen - 1
				} else {
					fi = int(math.Floor(u))
				}
				pushTap(off, fi, 1)
			}
			quantizeTapWeights(plan.taps, off, len(plan.taps))
		} else {
			switch filter {
			case FilterNearest:
				ci := clampSrc(int(math.Floor(u)))
				if ci < plan.minSrc {
					plan.minSrc = ci
				}
				if ci > plan.maxSrc {
					plan.maxSrc = ci
				}
				plan.taps = append(plan.taps, axisTap{idx: ci, w: 1, wi: fixedWeightScale})
			case FilterBicubic:
				f := u - 0.5
				i0 := int(math.Floor(f))
				t := f - float64(i0)
				for k := range 4 {
					pushTap(off, i0+k-1, float32(catmullRom(float64(k-1)-t)))
				}
				quantizeTapWeights(plan.taps, off, len(plan.taps))
				t0, t1, t2, t3 := plan.taps[off], plan.taps[off+1], plan.taps[off+2], plan.taps[off+3]
				plan.cubicTaps = append(plan.cubicTaps, horizCubicTap{
					i0: int32(t0.idx), i1: int32(t1.idx), i2: int32(t2.idx), i3: int32(t3.idx),
					w0: int16(t0.wi), w1: int16(t1.wi), w2: int16(t2.wi), w3: int16(t3.wi),
				})
			default:
				f := u - 0.5
				i0 := int(math.Floor(f))
				t := float32(f - float64(i0))
				w1 := int32(math.Round(float64(t) * fixedWeightScale))
				w0 := fixedWeightScale - w1
				c0 := clampSrc(i0)
				c1 := clampSrc(i0 + 1)
				if c0 < plan.minSrc {
					plan.minSrc = c0
				}
				if c0 > plan.maxSrc {
					plan.maxSrc = c0
				}
				if c1 < plan.minSrc {
					plan.minSrc = c1
				}
				if c1 > plan.maxSrc {
					plan.maxSrc = c1
				}
				plan.taps = append(plan.taps, axisTap{idx: c0, w: 1 - t, wi: w0})
				plan.taps = append(plan.taps, axisTap{idx: c1, w: t, wi: w1})
				plan.bilinearTaps = append(plan.bilinearTaps, horizBilinearTap{i0: int32(c0), i1: int32(c1), w0: uint16(w0), w1: uint16(w1)})
			}
		}
		plan.dst = append(plan.dst, d)
		plan.tapOff = append(plan.tapOff, off)
		plan.tapLen = append(plan.tapLen, len(plan.taps)-off)
	}
	if boxArea && plan.nonNegative && len(plan.dst) > 0 && len(plan.taps) == len(plan.dst)*2 {
		allTwo := true
		for _, tl := range plan.tapLen {
			if tl != 2 {
				allTwo = false
				break
			}
		}
		if allTwo {
			plan.bilinear = true
			nDst := len(plan.dst)
			if cap(plan.bilinearTaps) < nDst {
				plan.bilinearTaps = make([]horizBilinearTap, nDst)
			} else {
				plan.bilinearTaps = plan.bilinearTaps[:nDst]
			}
			for i := range nDst {
				t0, t1 := plan.taps[i*2], plan.taps[i*2+1]
				plan.bilinearTaps[i] = horizBilinearTap{i0: int32(t0.idx), i1: int32(t1.idx), w0: uint16(t0.wi), w1: uint16(t1.wi)}
			}
		}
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

// blendPremulRowRGBA8SWAR 将源RGBA8预乘行按SourceOver通过SIMD或SWAR回退混合到目标行
// 入参: dst 目标行切片, src 源行切片, count 像素数
func blendPremulRowRGBA8SWAR(dst, src []byte, count int) {
	if count <= 0 {
		return
	}
	if simdHasAVX2 || simdHasNEON {
		simdBlendPremulRow(dst, src, count, 255)
		return
	}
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

// countGray1WhiteBits 基于64位字加载与bits.OnesCount64高速统计1-bit MSB优先行在[x0,x1)内的白像素数
// 入参: row 1-bit源像素行, x0 起始像素索引(含), x1 结束像素索引(不含), invert true表示位1为黑位0为白
// 返回: int 白像素总数
func countGray1WhiteBits(row []byte, x0, x1 int, invert bool) int {
	if x0 >= x1 {
		return 0
	}
	b0 := x0 >> 3
	b1 := (x1 - 1) >> 3
	headMask := byte(0xFF >> uint(x0&7))
	tailMask := byte(0xFF << uint(7-((x1-1)&7)))
	var ones int
	if b0 == b1 {
		ones = bits.OnesCount8(row[b0] & headMask & tailMask)
	} else {
		ones = bits.OnesCount8(row[b0] & headMask)
		bi := b0 + 1
		for ; bi+8 <= b1; bi += 8 {
			ones += bits.OnesCount64(binary.LittleEndian.Uint64(row[bi:]))
		}
		for ; bi < b1; bi++ {
			ones += bits.OnesCount8(row[bi])
		}
		ones += bits.OnesCount8(row[b1] & tailMask)
	}
	if invert {
		return (x1 - x0) - ones
	}
	return ones
}

// resampleRowGray1FixedU16 对单行PixelGray1位图执行bits.OnesCount64加速的14位定点水平卷积并输出16位定点RGBA行
// 入参: sRow 1-bit源像素行, invert true表示位1为黑位0为白, plan 水平采样计划(非负权重), hRow 输出16位定点RGBA行
func resampleRowGray1FixedU16(sRow []byte, invert bool, plan *axisPlan, hRow [][4]uint16) {
	outN := len(plan.dst)
	if outN == 0 {
		return
	}
	_ = hRow[outN-1]
	invBit := uint8(0)
	if invert {
		invBit = 1
	}
	taps := plan.taps
	tapOff := plan.tapOff[:outN]
	if plan.nearest {
		for xi := range outN {
			idx := taps[tapOff[xi]].idx
			b := ((sRow[idx>>3] >> uint(7-(idx&7))) & 1) ^ invBit
			var v uint16
			if b != 0 {
				v = 255 << 8
			}
			hRow[xi] = [4]uint16{v, v, v, 255 << 8}
		}
		return
	}
	tapLen := plan.tapLen[:outN]
	for xi := range outN {
		off := tapOff[xi]
		n := tapLen[xi]
		var acc uint32
		if n == 2 {
			t0, t1 := taps[off], taps[off+1]
			if (((sRow[t0.idx>>3] >> uint(7-(t0.idx&7))) & 1) ^ invBit) != 0 {
				acc += uint32(t0.wi)
			}
			if (((sRow[t1.idx>>3] >> uint(7-(t1.idx&7))) & 1) ^ invBit) != 0 {
				acc += uint32(t1.wi)
			}
		} else if n >= 4 && taps[off+1].wi == taps[off+n-2].wi && taps[off+n-1].idx-taps[off].idx == n-1 && taps[off+1].idx == taps[off].idx+1 {
			i0 := taps[off].idx
			iLast := taps[off+n-1].idx
			if (((sRow[i0>>3] >> uint(7-(i0&7))) & 1) ^ invBit) != 0 {
				acc += uint32(taps[off].wi)
			}
			if (((sRow[iLast>>3] >> uint(7-(iLast&7))) & 1) ^ invBit) != 0 {
				acc += uint32(taps[off+n-1].wi)
			}
			acc += uint32(countGray1WhiteBits(sRow, i0+1, iLast, invert)) * uint32(taps[off+1].wi)
		} else {
			for _, tap := range taps[off : off+n] {
				if (((sRow[tap.idx>>3] >> uint(7-(tap.idx&7))) & 1) ^ invBit) != 0 {
					acc += uint32(tap.wi)
				}
			}
		}
		v := uint16((acc*255 + fixedHorizHalf) >> fixedHorizShift)
		hRow[xi] = [4]uint16{v, v, v, 255 << 8}
	}
}

// resampleRowGray8FixedU16 对单行PixelGray8像素执行SIMD加速的14位定点水平卷积并输出16位定点RGBA行
// 入参: sRow 8位灰度源像素行, plan 水平采样计划(非负权重), hRow 输出16位定点RGBA行
func resampleRowGray8FixedU16(sRow []byte, plan *axisPlan, hRow [][4]uint16) {
	outN := len(plan.dst)
	if outN == 0 {
		return
	}
	_ = hRow[outN-1]
	if plan.maxSrc >= 0 {
		_ = sRow[plan.maxSrc]
	}
	if plan.bilinear {
		simdResampleHorizGray8BilinearU16(sRow, plan.bilinearTaps[:outN], hRow, outN)
		return
	}
	if plan.nearest {
		taps := plan.taps
		tapOff := plan.tapOff[:outN]
		for xi := range outN {
			v := uint16(sRow[taps[tapOff[xi]].idx]) << 8
			hRow[xi] = [4]uint16{v, v, v, 255 << 8}
		}
		return
	}
	simdResampleHorizGray8MultiU16(sRow, plan.taps, plan.tapOff[:outN], plan.tapLen[:outN], hRow, outN)
}

// resampleRowRGBA8FixedU16 对单行RGBA8像素执行SIMD双线性或SWAR双通道14位定点水平卷积并输出16位定点行
// 入参: sRow 源像素行, plan 水平采样计划(非负权重), hRow 输出16位定点RGBA行
func resampleRowRGBA8FixedU16(sRow []byte, plan *axisPlan, hRow [][4]uint16) {
	outN := len(plan.dst)
	if outN == 0 {
		return
	}
	_ = hRow[outN-1]
	if plan.maxSrc >= 0 {
		_ = sRow[plan.maxSrc*4+3]
	}
	if plan.bilinear {
		simdResampleHorizBilinearU16(sRow, plan.bilinearTaps[:outN], hRow, outN)
		return
	}
	if plan.nearest {
		taps := plan.taps
		tapOff := plan.tapOff[:outN]
		xi := 0
		for ; xi+4 <= outN; xi += 4 {
			p0 := binary.LittleEndian.Uint32(sRow[taps[tapOff[xi]].idx*4:])
			p1 := binary.LittleEndian.Uint32(sRow[taps[tapOff[xi+1]].idx*4:])
			p2 := binary.LittleEndian.Uint32(sRow[taps[tapOff[xi+2]].idx*4:])
			p3 := binary.LittleEndian.Uint32(sRow[taps[tapOff[xi+3]].idx*4:])
			hRow[xi] = [4]uint16{uint16(p0&0xFF) << 8, uint16((p0>>8)&0xFF) << 8, uint16((p0>>16)&0xFF) << 8, uint16(p0>>24) << 8}
			hRow[xi+1] = [4]uint16{uint16(p1&0xFF) << 8, uint16((p1>>8)&0xFF) << 8, uint16((p1>>16)&0xFF) << 8, uint16(p1>>24) << 8}
			hRow[xi+2] = [4]uint16{uint16(p2&0xFF) << 8, uint16((p2>>8)&0xFF) << 8, uint16((p2>>16)&0xFF) << 8, uint16(p2>>24) << 8}
			hRow[xi+3] = [4]uint16{uint16(p3&0xFF) << 8, uint16((p3>>8)&0xFF) << 8, uint16((p3>>16)&0xFF) << 8, uint16(p3>>24) << 8}
		}
		for ; xi < outN; xi++ {
			p := binary.LittleEndian.Uint32(sRow[taps[tapOff[xi]].idx*4:])
			hRow[xi] = [4]uint16{uint16(p&0xFF) << 8, uint16((p>>8)&0xFF) << 8, uint16((p>>16)&0xFF) << 8, uint16(p>>24) << 8}
		}
		return
	}
	simdResampleHorizMultiU16(sRow, plan.taps, plan.tapOff[:outN], plan.tapLen[:outN], hRow, outN)
}

// writeVertFixedOpaqueRow 对连续或非连续不透明行执行边界检查消除、专核展开与4像素直写RGBA8
// 入参: dRow 目标行切片, dstXs 目标X数组, originX 目标原点X, contiguousX 目标X是否连续, tapRows 垂直采样行数组, tapW 14位定点权重, nTaps 采样行数, outW 输出宽度
func writeVertFixedOpaqueRow(dRow []byte, dstXs []int, originX int, contiguousX bool, tapRows [][][4]uint16, tapW []uint32, nTaps, outW int) {
	if outW == 0 {
		return
	}
	if contiguousX {
		if (simdHasAVX2 || simdHasNEON) && outW >= 4 && nTaps <= 64 {
			simdWriteVertFixedRow(dRow, tapRows, tapW, nTaps, outW, true)
			return
		}
		_ = dRow[outW*4-1]
		switch nTaps {
		case 1:
			r0 := tapRows[0][:outW]
			xi := 0
			for ; xi+4 <= outW; xi += 4 {
				p0, p1, p2, p3 := r0[xi], r0[xi+1], r0[xi+2], r0[xi+3]
				c0 := ((uint32(p0[0]) + 128) >> 8) | (((uint32(p0[1]) + 128) >> 8) << 8) | (((uint32(p0[2]) + 128) >> 8) << 16) | 0xFF000000
				c1 := ((uint32(p1[0]) + 128) >> 8) | (((uint32(p1[1]) + 128) >> 8) << 8) | (((uint32(p1[2]) + 128) >> 8) << 16) | 0xFF000000
				c2 := ((uint32(p2[0]) + 128) >> 8) | (((uint32(p2[1]) + 128) >> 8) << 8) | (((uint32(p2[2]) + 128) >> 8) << 16) | 0xFF000000
				c3 := ((uint32(p3[0]) + 128) >> 8) | (((uint32(p3[1]) + 128) >> 8) << 8) | (((uint32(p3[2]) + 128) >> 8) << 16) | 0xFF000000
				do := xi * 4
				binary.LittleEndian.PutUint64(dRow[do:], uint64(c0)|uint64(c1)<<32)
				binary.LittleEndian.PutUint64(dRow[do+8:], uint64(c2)|uint64(c3)<<32)
			}
			for ; xi < outW; xi++ {
				p := r0[xi]
				c := ((uint32(p[0]) + 128) >> 8) | (((uint32(p[1]) + 128) >> 8) << 8) | (((uint32(p[2]) + 128) >> 8) << 16) | 0xFF000000
				binary.LittleEndian.PutUint32(dRow[xi*4:], c)
			}
			return
		case 2:
			r0, r1 := tapRows[0][:outW], tapRows[1][:outW]
			w0, w1 := tapW[0], tapW[1]
			xi := 0
			for ; xi+4 <= outW; xi += 4 {
				p00, p10 := r0[xi], r1[xi]
				p01, p11 := r0[xi+1], r1[xi+1]
				p02, p12 := r0[xi+2], r1[xi+2]
				p03, p13 := r0[xi+3], r1[xi+3]
				c0 := ((uint32(p00[0])*w0 + uint32(p10[0])*w1 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(p00[1])*w0 + uint32(p10[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(p00[2])*w0 + uint32(p10[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				c1 := ((uint32(p01[0])*w0 + uint32(p11[0])*w1 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(p01[1])*w0 + uint32(p11[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(p01[2])*w0 + uint32(p11[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				c2 := ((uint32(p02[0])*w0 + uint32(p12[0])*w1 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(p02[1])*w0 + uint32(p12[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(p02[2])*w0 + uint32(p12[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				c3 := ((uint32(p03[0])*w0 + uint32(p13[0])*w1 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(p03[1])*w0 + uint32(p13[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(p03[2])*w0 + uint32(p13[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				do := xi * 4
				binary.LittleEndian.PutUint64(dRow[do:], uint64(c0)|uint64(c1)<<32)
				binary.LittleEndian.PutUint64(dRow[do+8:], uint64(c2)|uint64(c3)<<32)
			}
			for ; xi < outW; xi++ {
				p0, p1 := r0[xi], r1[xi]
				c := ((uint32(p0[0])*w0 + uint32(p1[0])*w1 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(p0[1])*w0 + uint32(p1[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(p0[2])*w0 + uint32(p1[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				binary.LittleEndian.PutUint32(dRow[xi*4:], c)
			}
			return
		case 3:
			r0, r1, r2 := tapRows[0][:outW], tapRows[1][:outW], tapRows[2][:outW]
			w0, w1, w2 := tapW[0], tapW[1], tapW[2]
			xi := 0
			for ; xi+4 <= outW; xi += 4 {
				a0, b0, c0p := r0[xi], r1[xi], r2[xi]
				a1, b1, c1p := r0[xi+1], r1[xi+1], r2[xi+1]
				a2, b2, c2p := r0[xi+2], r1[xi+2], r2[xi+2]
				a3, b3, c3p := r0[xi+3], r1[xi+3], r2[xi+3]
				p0 := ((uint32(a0[0])*w0 + uint32(b0[0])*w1 + uint32(c0p[0])*w2 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a0[1])*w0 + uint32(b0[1])*w1 + uint32(c0p[1])*w2 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a0[2])*w0 + uint32(b0[2])*w1 + uint32(c0p[2])*w2 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				p1 := ((uint32(a1[0])*w0 + uint32(b1[0])*w1 + uint32(c1p[0])*w2 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a1[1])*w0 + uint32(b1[1])*w1 + uint32(c1p[1])*w2 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a1[2])*w0 + uint32(b1[2])*w1 + uint32(c1p[2])*w2 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				p2 := ((uint32(a2[0])*w0 + uint32(b2[0])*w1 + uint32(c2p[0])*w2 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a2[1])*w0 + uint32(b2[1])*w1 + uint32(c2p[1])*w2 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a2[2])*w0 + uint32(b2[2])*w1 + uint32(c2p[2])*w2 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				p3 := ((uint32(a3[0])*w0 + uint32(b3[0])*w1 + uint32(c3p[0])*w2 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a3[1])*w0 + uint32(b3[1])*w1 + uint32(c3p[1])*w2 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a3[2])*w0 + uint32(b3[2])*w1 + uint32(c3p[2])*w2 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				do := xi * 4
				binary.LittleEndian.PutUint64(dRow[do:], uint64(p0)|uint64(p1)<<32)
				binary.LittleEndian.PutUint64(dRow[do+8:], uint64(p2)|uint64(p3)<<32)
			}
			for ; xi < outW; xi++ {
				a, b, cp := r0[xi], r1[xi], r2[xi]
				p := ((uint32(a[0])*w0 + uint32(b[0])*w1 + uint32(cp[0])*w2 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a[1])*w0 + uint32(b[1])*w1 + uint32(cp[1])*w2 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a[2])*w0 + uint32(b[2])*w1 + uint32(cp[2])*w2 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				binary.LittleEndian.PutUint32(dRow[xi*4:], p)
			}
			return
		case 4:
			r0, r1, r2, r3 := tapRows[0][:outW], tapRows[1][:outW], tapRows[2][:outW], tapRows[3][:outW]
			w0, w1, w2, w3 := tapW[0], tapW[1], tapW[2], tapW[3]
			xi := 0
			for ; xi+4 <= outW; xi += 4 {
				a0, b0, c0p, d0p := r0[xi], r1[xi], r2[xi], r3[xi]
				a1, b1, c1p, d1p := r0[xi+1], r1[xi+1], r2[xi+1], r3[xi+1]
				a2, b2, c2p, d2p := r0[xi+2], r1[xi+2], r2[xi+2], r3[xi+2]
				a3, b3, c3p, d3p := r0[xi+3], r1[xi+3], r2[xi+3], r3[xi+3]
				p0 := ((uint32(a0[0])*w0 + uint32(b0[0])*w1 + uint32(c0p[0])*w2 + uint32(d0p[0])*w3 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a0[1])*w0 + uint32(b0[1])*w1 + uint32(c0p[1])*w2 + uint32(d0p[1])*w3 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a0[2])*w0 + uint32(b0[2])*w1 + uint32(c0p[2])*w2 + uint32(d0p[2])*w3 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				p1 := ((uint32(a1[0])*w0 + uint32(b1[0])*w1 + uint32(c1p[0])*w2 + uint32(d1p[0])*w3 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a1[1])*w0 + uint32(b1[1])*w1 + uint32(c1p[1])*w2 + uint32(d1p[1])*w3 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a1[2])*w0 + uint32(b1[2])*w1 + uint32(c1p[2])*w2 + uint32(d1p[2])*w3 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				p2 := ((uint32(a2[0])*w0 + uint32(b2[0])*w1 + uint32(c2p[0])*w2 + uint32(d2p[0])*w3 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a2[1])*w0 + uint32(b2[1])*w1 + uint32(c2p[1])*w2 + uint32(d2p[1])*w3 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a2[2])*w0 + uint32(b2[2])*w1 + uint32(c2p[2])*w2 + uint32(d2p[2])*w3 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				p3 := ((uint32(a3[0])*w0 + uint32(b3[0])*w1 + uint32(c3p[0])*w2 + uint32(d3p[0])*w3 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a3[1])*w0 + uint32(b3[1])*w1 + uint32(c3p[1])*w2 + uint32(d3p[1])*w3 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a3[2])*w0 + uint32(b3[2])*w1 + uint32(c3p[2])*w2 + uint32(d3p[2])*w3 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				do := xi * 4
				binary.LittleEndian.PutUint64(dRow[do:], uint64(p0)|uint64(p1)<<32)
				binary.LittleEndian.PutUint64(dRow[do+8:], uint64(p2)|uint64(p3)<<32)
			}
			for ; xi < outW; xi++ {
				a, b, cp, dp := r0[xi], r1[xi], r2[xi], r3[xi]
				p := ((uint32(a[0])*w0 + uint32(b[0])*w1 + uint32(cp[0])*w2 + uint32(dp[0])*w3 + fixedVertHalf) >> fixedVertShift) |
					(((uint32(a[1])*w0 + uint32(b[1])*w1 + uint32(cp[1])*w2 + uint32(dp[1])*w3 + fixedVertHalf) >> fixedVertShift) << 8) |
					(((uint32(a[2])*w0 + uint32(b[2])*w1 + uint32(cp[2])*w2 + uint32(dp[2])*w3 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
				binary.LittleEndian.PutUint32(dRow[xi*4:], p)
			}
			return
		}
		for k := range nTaps {
			tapRows[k] = tapRows[k][:outW]
		}
		xi := 0
		for ; xi+4 <= outW; xi += 4 {
			var r0, g0, b0, r1, g1, b1, r2, g2, b2, r3, g3, b3 uint32
			for k := range nTaps {
				row := tapRows[k][xi : xi+4]
				w := tapW[k]
				q0, q1, q2, q3 := row[0], row[1], row[2], row[3]
				r0 += uint32(q0[0]) * w
				g0 += uint32(q0[1]) * w
				b0 += uint32(q0[2]) * w
				r1 += uint32(q1[0]) * w
				g1 += uint32(q1[1]) * w
				b1 += uint32(q1[2]) * w
				r2 += uint32(q2[0]) * w
				g2 += uint32(q2[1]) * w
				b2 += uint32(q2[2]) * w
				r3 += uint32(q3[0]) * w
				g3 += uint32(q3[1]) * w
				b3 += uint32(q3[2]) * w
			}
			c0 := ((r0 + fixedVertHalf) >> fixedVertShift) | (((g0 + fixedVertHalf) >> fixedVertShift) << 8) | (((b0 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
			c1 := ((r1 + fixedVertHalf) >> fixedVertShift) | (((g1 + fixedVertHalf) >> fixedVertShift) << 8) | (((b1 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
			c2 := ((r2 + fixedVertHalf) >> fixedVertShift) | (((g2 + fixedVertHalf) >> fixedVertShift) << 8) | (((b2 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
			c3 := ((r3 + fixedVertHalf) >> fixedVertShift) | (((g3 + fixedVertHalf) >> fixedVertShift) << 8) | (((b3 + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
			do := xi * 4
			binary.LittleEndian.PutUint64(dRow[do:], uint64(c0)|uint64(c1)<<32)
			binary.LittleEndian.PutUint64(dRow[do+8:], uint64(c2)|uint64(c3)<<32)
		}
		for ; xi < outW; xi++ {
			var r, g, b uint32
			for k := range nTaps {
				q := tapRows[k][xi]
				w := tapW[k]
				r += uint32(q[0]) * w
				g += uint32(q[1]) * w
				b += uint32(q[2]) * w
			}
			c := ((r + fixedVertHalf) >> fixedVertShift) | (((g + fixedVertHalf) >> fixedVertShift) << 8) | (((b + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
			binary.LittleEndian.PutUint32(dRow[xi*4:], c)
		}
		return
	}
	for xi, x := range dstXs {
		var r, g, b uint32
		for k := range nTaps {
			q := tapRows[k][xi]
			w := tapW[k]
			r += uint32(q[0]) * w
			g += uint32(q[1]) * w
			b += uint32(q[2]) * w
		}
		c := ((r + fixedVertHalf) >> fixedVertShift) | (((g + fixedVertHalf) >> fixedVertShift) << 8) | (((b + fixedVertHalf) >> fixedVertShift) << 16) | 0xFF000000
		binary.LittleEndian.PutUint32(dRow[(x-originX)*4:], c)
	}
}

// writeVertFixedDirectRow 对含透明通道的连续目标行执行4像素展开16位定点垂直卷积直写RGBA8
// 入参: dRow 目标行切片, tapRows 垂直采样行数组, tapW 14位定点权重, nTaps 采样行数, outW 输出宽度
func writeVertFixedDirectRow(dRow []byte, tapRows [][][4]uint16, tapW []uint32, nTaps, outW int) {
	if outW == 0 {
		return
	}
	if (simdHasAVX2 || simdHasNEON) && outW >= 4 && nTaps <= 64 {
		simdWriteVertFixedRow(dRow, tapRows, tapW, nTaps, outW, false)
		return
	}
	_ = dRow[outW*4-1]
	if nTaps == 2 {
		r0, r1 := tapRows[0][:outW], tapRows[1][:outW]
		w0, w1 := tapW[0], tapW[1]
		xi := 0
		for ; xi+4 <= outW; xi += 4 {
			p00, p10 := r0[xi], r1[xi]
			p01, p11 := r0[xi+1], r1[xi+1]
			p02, p12 := r0[xi+2], r1[xi+2]
			p03, p13 := r0[xi+3], r1[xi+3]
			c0 := ((uint32(p00[0])*w0 + uint32(p10[0])*w1 + fixedVertHalf) >> fixedVertShift) |
				(((uint32(p00[1])*w0 + uint32(p10[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
				(((uint32(p00[2])*w0 + uint32(p10[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) |
				(((uint32(p00[3])*w0 + uint32(p10[3])*w1 + fixedVertHalf) >> fixedVertShift) << 24)
			c1 := ((uint32(p01[0])*w0 + uint32(p11[0])*w1 + fixedVertHalf) >> fixedVertShift) |
				(((uint32(p01[1])*w0 + uint32(p11[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
				(((uint32(p01[2])*w0 + uint32(p11[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) |
				(((uint32(p01[3])*w0 + uint32(p11[3])*w1 + fixedVertHalf) >> fixedVertShift) << 24)
			c2 := ((uint32(p02[0])*w0 + uint32(p12[0])*w1 + fixedVertHalf) >> fixedVertShift) |
				(((uint32(p02[1])*w0 + uint32(p12[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
				(((uint32(p02[2])*w0 + uint32(p12[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) |
				(((uint32(p02[3])*w0 + uint32(p12[3])*w1 + fixedVertHalf) >> fixedVertShift) << 24)
			c3 := ((uint32(p03[0])*w0 + uint32(p13[0])*w1 + fixedVertHalf) >> fixedVertShift) |
				(((uint32(p03[1])*w0 + uint32(p13[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
				(((uint32(p03[2])*w0 + uint32(p13[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) |
				(((uint32(p03[3])*w0 + uint32(p13[3])*w1 + fixedVertHalf) >> fixedVertShift) << 24)
			do := xi * 4
			binary.LittleEndian.PutUint64(dRow[do:], uint64(c0)|uint64(c1)<<32)
			binary.LittleEndian.PutUint64(dRow[do+8:], uint64(c2)|uint64(c3)<<32)
		}
		for ; xi < outW; xi++ {
			p0, p1 := r0[xi], r1[xi]
			c := ((uint32(p0[0])*w0 + uint32(p1[0])*w1 + fixedVertHalf) >> fixedVertShift) |
				(((uint32(p0[1])*w0 + uint32(p1[1])*w1 + fixedVertHalf) >> fixedVertShift) << 8) |
				(((uint32(p0[2])*w0 + uint32(p1[2])*w1 + fixedVertHalf) >> fixedVertShift) << 16) |
				(((uint32(p0[3])*w0 + uint32(p1[3])*w1 + fixedVertHalf) >> fixedVertShift) << 24)
			binary.LittleEndian.PutUint32(dRow[xi*4:], c)
		}
		return
	}
	for k := range nTaps {
		tapRows[k] = tapRows[k][:outW]
	}
	xi := 0
	for ; xi+4 <= outW; xi += 4 {
		var r0, g0, b0, a0, r1, g1, b1, a1, r2, g2, b2, a2, r3, g3, b3, a3 uint32
		for k := range nTaps {
			row := tapRows[k][xi : xi+4]
			w := tapW[k]
			q0, q1, q2, q3 := row[0], row[1], row[2], row[3]
			r0 += uint32(q0[0]) * w
			g0 += uint32(q0[1]) * w
			b0 += uint32(q0[2]) * w
			a0 += uint32(q0[3]) * w
			r1 += uint32(q1[0]) * w
			g1 += uint32(q1[1]) * w
			b1 += uint32(q1[2]) * w
			a1 += uint32(q1[3]) * w
			r2 += uint32(q2[0]) * w
			g2 += uint32(q2[1]) * w
			b2 += uint32(q2[2]) * w
			a2 += uint32(q2[3]) * w
			r3 += uint32(q3[0]) * w
			g3 += uint32(q3[1]) * w
			b3 += uint32(q3[2]) * w
			a3 += uint32(q3[3]) * w
		}
		c0 := ((r0 + fixedVertHalf) >> fixedVertShift) | (((g0 + fixedVertHalf) >> fixedVertShift) << 8) | (((b0 + fixedVertHalf) >> fixedVertShift) << 16) | (((a0 + fixedVertHalf) >> fixedVertShift) << 24)
		c1 := ((r1 + fixedVertHalf) >> fixedVertShift) | (((g1 + fixedVertHalf) >> fixedVertShift) << 8) | (((b1 + fixedVertHalf) >> fixedVertShift) << 16) | (((a1 + fixedVertHalf) >> fixedVertShift) << 24)
		c2 := ((r2 + fixedVertHalf) >> fixedVertShift) | (((g2 + fixedVertHalf) >> fixedVertShift) << 8) | (((b2 + fixedVertHalf) >> fixedVertShift) << 16) | (((a2 + fixedVertHalf) >> fixedVertShift) << 24)
		c3 := ((r3 + fixedVertHalf) >> fixedVertShift) | (((g3 + fixedVertHalf) >> fixedVertShift) << 8) | (((b3 + fixedVertHalf) >> fixedVertShift) << 16) | (((a3 + fixedVertHalf) >> fixedVertShift) << 24)
		do := xi * 4
		binary.LittleEndian.PutUint64(dRow[do:], uint64(c0)|uint64(c1)<<32)
		binary.LittleEndian.PutUint64(dRow[do+8:], uint64(c2)|uint64(c3)<<32)
	}
	for ; xi < outW; xi++ {
		var r, g, b, a uint32
		for k := range nTaps {
			q := tapRows[k][xi]
			w := tapW[k]
			r += uint32(q[0]) * w
			g += uint32(q[1]) * w
			b += uint32(q[2]) * w
			a += uint32(q[3]) * w
		}
		c := ((r + fixedVertHalf) >> fixedVertShift) | (((g + fixedVertHalf) >> fixedVertShift) << 8) | (((b + fixedVertHalf) >> fixedVertShift) << 16) | (((a + fixedVertHalf) >> fixedVertShift) << 24)
		binary.LittleEndian.PutUint32(dRow[xi*4:], c)
	}
}

// clampI32Byte 将有符号32位整数钳位为无符号8位像素通道
// 入参: v 原始通道值
// 返回: uint8 钳位后通道值
func clampI32Byte(v int32) uint8 {
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(v)
}

// writeVertFixedGeneralRow 对带裁剪掩码、透明度或任意混合模式的非负核RGBA8行执行64-bit SWAR裁剪分段与16位定点垂直卷积合成
// 入参: dRow 目标行切片, dstXs 目标X数组, originX 目标原点X, tileMinX 瓦片最小X, contiguousX 目标X是否连续, clipMaskRow 当前行裁剪掩码, tapRows 垂直采样行数组, tapW 14位定点权重, nTaps 采样行数, opaque 源是否不透明, op16 16位定点透明度(65536表示1.0), blend 混合模式
func writeVertFixedGeneralRow(dRow []byte, dstXs []int, originX, tileMinX int, contiguousX bool, clipMaskRow []byte, tapRows [][][4]uint16, tapW []uint32, nTaps int, opaque bool, op16 uint32, blend BlendMode) {
	normalBlend := blend == BlendNormal
	outW := len(dstXs)
	if outW == 0 {
		return
	}
	opByte := uint32(255)
	if op16 < 65536 {
		opByte = (op16*255 + 32768) >> 16
	}
	if contiguousX && nTaps <= 64 {
		x0 := dstXs[0]
		dBase := x0 - originX
		var subRows [64][][4]uint16
		var tmp [tileSize * 4]byte
		if clipMaskRow == nil {
			for off := 0; off < outW; off += tileSize {
				chunk := min(tileSize, outW-off)
				for k := range nTaps {
					subRows[k] = tapRows[k][off : off+chunk]
				}
				if opaque {
					writeVertFixedOpaqueRow(tmp[:chunk*4], nil, 0, true, subRows[:nTaps], tapW, nTaps, chunk)
				} else {
					writeVertFixedDirectRow(tmp[:chunk*4], subRows[:nTaps], tapW, nTaps, chunk)
				}
				do := (dBase + off) * 4
				if normalBlend {
					simdBlendPremulRow(dRow[do:], tmp[:chunk*4], chunk, opByte)
				} else {
					blendRowRGBA8Mode(dRow[do:], tmp[:chunk*4], chunk, opByte, blend)
				}
			}
			return
		}
		mBase := x0 - tileMinX
		mask := clipMaskRow[mBase : mBase+outW]
		xi := 0
		for xi < outW {
			for xi+8 <= outW && binary.LittleEndian.Uint64(mask[xi:]) == 0 {
				xi += 8
			}
			for xi < outW && mask[xi] == 0 {
				xi++
			}
			if xi >= outW {
				break
			}
			cov := mask[xi]
			if cov == 255 {
				end := xi + 1
				for end+8 <= outW && binary.LittleEndian.Uint64(mask[end:]) == ^uint64(0) {
					end += 8
				}
				for end < outW && mask[end] == 255 {
					end++
				}
				runLen := end - xi
				if runLen >= 4 {
					if normalBlend && op16 >= 65536 {
						for k := range nTaps {
							subRows[k] = tapRows[k][xi:end]
						}
						off := (dBase + xi) * 4
						if opaque {
							writeVertFixedOpaqueRow(dRow[off:off+runLen*4], nil, 0, true, subRows[:nTaps], tapW, nTaps, runLen)
						} else {
							writeVertFixedAlphaRow(dRow[off:off+runLen*4], nil, 0, true, subRows[:nTaps], tapW, nTaps, runLen)
						}
						xi = end
						continue
					}
					for done := 0; done < runLen; done += tileSize {
						chunk := min(tileSize, runLen-done)
						s0 := xi + done
						for k := range nTaps {
							subRows[k] = tapRows[k][s0 : s0+chunk]
						}
						if opaque {
							writeVertFixedOpaqueRow(tmp[:chunk*4], nil, 0, true, subRows[:nTaps], tapW, nTaps, chunk)
						} else {
							writeVertFixedDirectRow(tmp[:chunk*4], subRows[:nTaps], tapW, nTaps, chunk)
						}
						off := (dBase + s0) * 4
						if normalBlend {
							simdBlendPremulRow(dRow[off:], tmp[:chunk*4], chunk, opByte)
						} else {
							blendRowRGBA8Mode(dRow[off:], tmp[:chunk*4], chunk, opByte, blend)
						}
					}
					xi = end
					continue
				}
			}
			var r, g, b, a uint32
			if opaque {
				for k := range nTaps {
					q := tapRows[k][xi]
					w := tapW[k]
					r += uint32(q[0]) * w
					g += uint32(q[1]) * w
					b += uint32(q[2]) * w
				}
				a = 255 << fixedVertShift
			} else {
				for k := range nTaps {
					q := tapRows[k][xi]
					w := tapW[k]
					r += uint32(q[0]) * w
					g += uint32(q[1]) * w
					b += uint32(q[2]) * w
					a += uint32(q[3]) * w
				}
			}
			var r8, g8, b8, a8 uint8
			if op16 >= 65536 {
				r8 = uint8((r + fixedVertHalf) >> fixedVertShift)
				g8 = uint8((g + fixedVertHalf) >> fixedVertShift)
				b8 = uint8((b + fixedVertHalf) >> fixedVertShift)
				a8 = uint8((a + fixedVertHalf) >> fixedVertShift)
			} else {
				op64 := uint64(op16)
				r8 = uint8((uint64((r+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
				g8 = uint8((uint64((g+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
				b8 = uint8((uint64((b+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
				a8 = uint8((uint64((a+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
			}
			if a8 != 0 || !normalBlend {
				off := (dBase + xi) * 4
				if normalBlend && cov == 255 && a8 == 255 {
					binary.LittleEndian.PutUint32(dRow[off:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
				} else {
					blendPixelRGBA8(dRow[off:], r8, g8, b8, a8, cov, blend)
				}
			}
			xi++
		}
		return
	}
	for xi, x := range dstXs {
		cov := uint8(255)
		if clipMaskRow != nil {
			cov = clipMaskRow[x-tileMinX]
			if cov == 0 {
				continue
			}
		}
		var r, g, b, a uint32
		if opaque {
			for k := range nTaps {
				q := tapRows[k][xi]
				w := tapW[k]
				r += uint32(q[0]) * w
				g += uint32(q[1]) * w
				b += uint32(q[2]) * w
			}
			a = 255 << fixedVertShift
		} else {
			for k := range nTaps {
				q := tapRows[k][xi]
				w := tapW[k]
				r += uint32(q[0]) * w
				g += uint32(q[1]) * w
				b += uint32(q[2]) * w
				a += uint32(q[3]) * w
			}
		}
		var r8, g8, b8, a8 uint8
		if op16 >= 65536 {
			r8 = uint8((r + fixedVertHalf) >> fixedVertShift)
			g8 = uint8((g + fixedVertHalf) >> fixedVertShift)
			b8 = uint8((b + fixedVertHalf) >> fixedVertShift)
			a8 = uint8((a + fixedVertHalf) >> fixedVertShift)
		} else {
			op64 := uint64(op16)
			r8 = uint8((uint64((r+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
			g8 = uint8((uint64((g+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
			b8 = uint8((uint64((b+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
			a8 = uint8((uint64((a+(1<<13))>>14)*op64 + (1 << 23)) >> 24)
		}
		if a8 == 0 && normalBlend {
			continue
		}
		off := (x - originX) * 4
		if normalBlend && cov == 255 && a8 == 255 {
			binary.LittleEndian.PutUint32(dRow[off:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
			continue
		}
		blendPixelRGBA8(dRow[off:], r8, g8, b8, a8, cov, blend)
	}
}

// writeVertFixedAlphaRow 对含透明通道的RGBA8行执行SIMD垂直卷积与SourceOver混合或SWAR回退
// 入参: dRow 目标行切片, dstXs 目标X数组, originX 目标原点X, contiguousX 目标X是否连续, tapRows 垂直采样行数组, tapW 14位定点权重, nTaps 采样行数, outW 输出宽度
func writeVertFixedAlphaRow(dRow []byte, dstXs []int, originX int, contiguousX bool, tapRows [][][4]uint16, tapW []uint32, nTaps, outW int) {
	if outW == 0 {
		return
	}
	if contiguousX && (simdHasAVX2 || simdHasNEON) && outW >= 4 && nTaps <= 64 {
		var tmp [tileSize * 4]byte
		var subRows [64][][4]uint16
		for off := 0; off < outW; off += tileSize {
			chunk := min(tileSize, outW-off)
			if off == 0 && chunk == outW {
				simdWriteVertFixedRow(tmp[:chunk*4], tapRows, tapW, nTaps, chunk, false)
			} else {
				for k := range nTaps {
					subRows[k] = tapRows[k][off : off+chunk]
				}
				simdWriteVertFixedRow(tmp[:chunk*4], subRows[:nTaps], tapW, nTaps, chunk, false)
			}
			simdBlendPremulRow(dRow[off*4:], tmp[:chunk*4], chunk, 255)
		}
		return
	}
	if contiguousX {
		xi := 0
		for ; xi+4 <= outW; xi += 4 {
			var r0, g0, b0, a0, r1, g1, b1, a1, r2, g2, b2, a2, r3, g3, b3, a3 uint32
			for k := range nTaps {
				row := tapRows[k]
				w := tapW[k]
				q0, q1, q2, q3 := row[xi], row[xi+1], row[xi+2], row[xi+3]
				r0 += uint32(q0[0]) * w
				g0 += uint32(q0[1]) * w
				b0 += uint32(q0[2]) * w
				a0 += uint32(q0[3]) * w
				r1 += uint32(q1[0]) * w
				g1 += uint32(q1[1]) * w
				b1 += uint32(q1[2]) * w
				a1 += uint32(q1[3]) * w
				r2 += uint32(q2[0]) * w
				g2 += uint32(q2[1]) * w
				b2 += uint32(q2[2]) * w
				a2 += uint32(q2[3]) * w
				r3 += uint32(q3[0]) * w
				g3 += uint32(q3[1]) * w
				b3 += uint32(q3[2]) * w
				a3 += uint32(q3[3]) * w
			}
			do := xi * 4
			if av := (a0 + fixedVertHalf) >> fixedVertShift; av > 0 {
				s := ((r0 + fixedVertHalf) >> fixedVertShift) | (((g0 + fixedVertHalf) >> fixedVertShift) << 8) | (((b0 + fixedVertHalf) >> fixedVertShift) << 16) | av<<24
				blendPremulPixel32SWAR(dRow[do:], s)
			}
			if av := (a1 + fixedVertHalf) >> fixedVertShift; av > 0 {
				s := ((r1 + fixedVertHalf) >> fixedVertShift) | (((g1 + fixedVertHalf) >> fixedVertShift) << 8) | (((b1 + fixedVertHalf) >> fixedVertShift) << 16) | av<<24
				blendPremulPixel32SWAR(dRow[do+4:], s)
			}
			if av := (a2 + fixedVertHalf) >> fixedVertShift; av > 0 {
				s := ((r2 + fixedVertHalf) >> fixedVertShift) | (((g2 + fixedVertHalf) >> fixedVertShift) << 8) | (((b2 + fixedVertHalf) >> fixedVertShift) << 16) | av<<24
				blendPremulPixel32SWAR(dRow[do+8:], s)
			}
			if av := (a3 + fixedVertHalf) >> fixedVertShift; av > 0 {
				s := ((r3 + fixedVertHalf) >> fixedVertShift) | (((g3 + fixedVertHalf) >> fixedVertShift) << 8) | (((b3 + fixedVertHalf) >> fixedVertShift) << 16) | av<<24
				blendPremulPixel32SWAR(dRow[do+12:], s)
			}
		}
		for ; xi < outW; xi++ {
			var r, g, b, a uint32
			for k := range nTaps {
				q := tapRows[k][xi]
				w := tapW[k]
				r += uint32(q[0]) * w
				g += uint32(q[1]) * w
				b += uint32(q[2]) * w
				a += uint32(q[3]) * w
			}
			if av := (a + fixedVertHalf) >> fixedVertShift; av > 0 {
				s := ((r + fixedVertHalf) >> fixedVertShift) | (((g + fixedVertHalf) >> fixedVertShift) << 8) | (((b + fixedVertHalf) >> fixedVertShift) << 16) | av<<24
				blendPremulPixel32SWAR(dRow[xi*4:], s)
			}
		}
		return
	}
	for xi, x := range dstXs {
		var r, g, b, a uint32
		for k := range nTaps {
			q := tapRows[k][xi]
			w := tapW[k]
			r += uint32(q[0]) * w
			g += uint32(q[1]) * w
			b += uint32(q[2]) * w
			a += uint32(q[3]) * w
		}
		if av := (a + fixedVertHalf) >> fixedVertShift; av > 0 {
			s := ((r + fixedVertHalf) >> fixedVertShift) | (((g + fixedVertHalf) >> fixedVertShift) << 8) | (((b + fixedVertHalf) >> fixedVertShift) << 16) | av<<24
			blendPremulPixel32SWAR(dRow[(x-originX)*4:], s)
		}
	}
}

// drawAxisAlignedImage 对无错切的0°/90°/180°/270°轴对齐图像执行可分离两趟16位定点高速缩放与合成
// 入参: img 图像冷数据, blend 混合模式, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 可选裁剪掩码, ks 可选挖空状态
// 返回: bool 是否命中并完成可分离快路径
func drawAxisAlignedImage(img *compiledImageData, blend BlendMode, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, ks *knockoutState) bool {
	pre := img.imgPlan
	if pre == nil {
		return false
	}
	src := pre.src
	if src == nil {
		src = img.surface
	}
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
	axis0, axis90, filter := pre.axis0, pre.axis90, pre.filter
	copy11, offX, offY := pre.copy11, pre.offX, pre.offY
	xPlan := &xPlanVal
	yPlan := &yPlanVal
	fastSrcRGBA8 := src.Format == PixelRGBA8Premul
	fastSrcGray1 := src.Format == PixelGray1
	fastSrcGray8 := src.Format == PixelGray8
	fastSrcFixed := fastSrcRGBA8 || fastSrcGray1 || fastSrcGray8
	fastSrcRGBA16 := src.Format == PixelRGBA16Premul
	fastDstRGBA8 := ks == nil && target.Format == PixelRGBA8Premul && target.Space.IsSRGB() && src.Space.IsSRGB()
	opacity := img.opacity
	if copy11 && fastSrcGray1 && fastDstRGBA8 && blend == BlendNormal && clipMask == nil && opacity == 1 {
		x0 := xPlan.dst[0]
		count := len(xPlan.dst)
		sxStart := x0 + offX
		dx0 := (x0 - origin.X) * 4
		var xorMask byte
		if src.invert1Bit {
			xorMask = 0xFF
		}
		for _, y := range yPlan.dst {
			sRow := src.Data[(y+offY)*src.Stride:]
			dRow := target.Data[(y-origin.Y)*target.Stride+dx0 : (y-origin.Y)*target.Stride+dx0+count*4]
			sx := sxStart
			di := 0
			rem := count
			if head := sx & 7; head != 0 {
				b := sRow[sx>>3] ^ xorMask
				take := min(8-head, rem)
				copy(dRow[di:di+take*4], packed1BitLUT[b][head*4:(head+take)*4])
				sx += take
				di += take * 4
				rem -= take
			}
			bx := sx >> 3
			for rem >= 8 {
				copy(dRow[di:di+32], packed1BitLUT[sRow[bx]^xorMask][:])
				bx++
				di += 32
				rem -= 8
			}
			if rem > 0 {
				copy(dRow[di:di+rem*4], packed1BitLUT[sRow[bx]^xorMask][:rem*4])
			}
		}
		return true
	}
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
	if axis0 && xPlan.nearest && yPlan.nearest && fastSrcRGBA8 && fastDstRGBA8 && blend == BlendNormal && clipMask == nil && opacity == 1 {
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
	clampCubic := !pre.boxX && !pre.boxY && filter == FilterBicubic
	if axis0 && fastSrcFixed && fastDstRGBA8 && xPlan.nonNegative && yPlan.nonNegative {
		outW := len(xPlan.dst)
		spanY := yPlan.maxSrc - yPlan.minSrc + 1
		slots := nextPow2(min(spanY, yPlan.maxSrcSpan()))
		slotMask := slots - 1
		need := slots * outW
		if cap(sc.horizU16) < need {
			sc.horizU16 = make([][4]uint16, need)
		}
		horiz := sc.horizU16[:need]
		slotTag := sc.prepareRingSlots(slots)
		contiguousX := xPlan.dst[outW-1]-xPlan.dst[0]+1 == outW
		dx0 := (xPlan.dst[0] - origin.X) * 4
		directNormal := clipMask == nil && opacity == 1 && blend == BlendNormal
		op16 := uint32(65536)
		if opacity < 1 {
			op16 = uint32(math.Round(float64(opacity) * 65536.0))
		}
		var tapRowsBuf [64][][4]uint16
		var tapWBuf [64]uint32
		var dynRows [][][4]uint16
		var dynW []uint32
		for yi, y := range yPlan.dst {
			yOff := yPlan.tapOff[yi]
			nTaps := yPlan.tapLen[yi]
			yEnd := yOff + nTaps
			for ti := yOff; ti < yEnd; ti++ {
				sy := yPlan.taps[ti].idx
				slot := (sy - yPlan.minSrc) & slotMask
				if slotTag[slot] != sy {
					dstSlot := horiz[slot*outW : (slot+1)*outW]
					if fastSrcRGBA8 {
						resampleRowRGBA8FixedU16(src.Data[sy*src.Stride:], xPlan, dstSlot)
					} else if fastSrcGray1 {
						resampleRowGray1FixedU16(src.Data[sy*src.Stride:], src.invert1Bit, xPlan, dstSlot)
					} else {
						resampleRowGray8FixedU16(src.Data[sy*src.Stride:], xPlan, dstSlot)
					}
					slotTag[slot] = sy
				}
			}
			var tRows [][][4]uint16
			var tW []uint32
			if nTaps <= len(tapRowsBuf) {
				tRows = tapRowsBuf[:nTaps]
				tW = tapWBuf[:nTaps]
			} else {
				if cap(dynRows) < nTaps {
					dynRows = make([][][4]uint16, nTaps)
					dynW = make([]uint32, nTaps)
				}
				tRows = dynRows[:nTaps]
				tW = dynW[:nTaps]
			}
			for k := range nTaps {
				tap := yPlan.taps[yOff+k]
				slot := (tap.idx - yPlan.minSrc) & slotMask
				tRows[k] = horiz[slot*outW : (slot+1)*outW]
				tW[k] = uint32(tap.wi)
			}
			dy := y - origin.Y
			if directNormal {
				var dRow []byte
				if contiguousX {
					dRow = target.Data[dy*target.Stride+dx0 : dy*target.Stride+dx0+outW*4]
				} else {
					dRow = target.Data[dy*target.Stride:]
				}
				if src.Opaque {
					writeVertFixedOpaqueRow(dRow, xPlan.dst, origin.X, contiguousX, tRows, tW, nTaps, outW)
				} else {
					writeVertFixedAlphaRow(dRow, xPlan.dst, origin.X, contiguousX, tRows, tW, nTaps, outW)
				}
				continue
			}
			var maskRow []byte
			if clipMask != nil {
				mOff := (y - tileRect.Min.Y) * tw
				maskRow = clipMask[mOff : mOff+tw]
			}
			writeVertFixedGeneralRow(target.Data[dy*target.Stride:], xPlan.dst, origin.X, tileRect.Min.X, contiguousX, maskRow, tRows, tW, nTaps, src.Opaque, op16, blend)
		}
		return true
	}
	if axis0 && fastSrcRGBA8 && fastDstRGBA8 && xPlan.cubic && yPlan.cubic {
		outW := len(xPlan.dst)
		spanY := yPlan.maxSrc - yPlan.minSrc + 1
		slots := nextPow2(min(spanY, yPlan.maxSrcSpan()))
		slotMask := slots - 1
		need := slots * outW
		if cap(sc.horizI16) < need {
			sc.horizI16 = make([][4]int16, need)
		}
		horiz := sc.horizI16[:need]
		slotTag := sc.prepareRingSlots(slots)
		contiguousX := xPlan.dst[outW-1]-xPlan.dst[0]+1 == outW
		dx0 := (xPlan.dst[0] - origin.X) * 4
		directNormal := clipMask == nil && opacity == 1 && blend == BlendNormal
		opByte := uint32(255)
		if opacity < 1 {
			opByte = uint32(math.Round(float64(opacity) * 255.0))
		}
		var tmp [tileSize * 4]byte
		for yi, y := range yPlan.dst {
			yOff := yPlan.tapOff[yi]
			var tRows [4][][4]int16
			var tW [4]int32
			for k := range 4 {
				tap := yPlan.taps[yOff+k]
				sy := tap.idx
				slot := (sy - yPlan.minSrc) & slotMask
				if slotTag[slot] != sy {
					simdResampleHorizCubicI16(src.Data[sy*src.Stride:], xPlan.cubicTaps[:outW], horiz[slot*outW:(slot+1)*outW], outW)
					slotTag[slot] = sy
				}
				tRows[k] = horiz[slot*outW : (slot+1)*outW]
				tW[k] = tap.wi
			}
			dy := y - origin.Y
			if directNormal && contiguousX && src.Opaque {
				simdWriteVertCubicI16Row(target.Data[dy*target.Stride+dx0:dy*target.Stride+dx0+outW*4], tRows, tW, outW, true)
				continue
			}
			if clipMask == nil && contiguousX {
				dRow := target.Data[dy*target.Stride+dx0:]
				for off := 0; off < outW; off += tileSize {
					chunk := min(tileSize, outW-off)
					subRows := [4][][4]int16{tRows[0][off : off+chunk], tRows[1][off : off+chunk], tRows[2][off : off+chunk], tRows[3][off : off+chunk]}
					simdWriteVertCubicI16Row(tmp[:chunk*4], subRows, tW, chunk, src.Opaque)
					if blend == BlendNormal {
						simdBlendPremulRow(dRow[off*4:], tmp[:chunk*4], chunk, opByte)
					} else {
						blendRowRGBA8Mode(dRow[off*4:], tmp[:chunk*4], chunk, opByte, blend)
					}
				}
				continue
			}
			dRow := target.Data[dy*target.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			if clipMask != nil && contiguousX {
				x0 := xPlan.dst[0]
				mBase := x0 - tileRect.Min.X
				mask := clipMask[mRow+mBase : mRow+mBase+outW]
				dBase := x0 - origin.X
				r0, r1, r2, r3 := tRows[0], tRows[1], tRows[2], tRows[3]
				w0, w1, w2, w3 := tW[0], tW[1], tW[2], tW[3]
				xi := 0
				for xi < outW {
					for xi+8 <= outW && binary.LittleEndian.Uint64(mask[xi:]) == 0 {
						xi += 8
					}
					for xi < outW && mask[xi] == 0 {
						xi++
					}
					if xi >= outW {
						break
					}
					cov := mask[xi]
					if cov == 255 {
						end := xi + 1
						for end+8 <= outW && binary.LittleEndian.Uint64(mask[end:]) == ^uint64(0) {
							end += 8
						}
						for end < outW && mask[end] == 255 {
							end++
						}
						runLen := end - xi
						if runLen >= 4 {
							for done := 0; done < runLen; done += tileSize {
								chunk := min(tileSize, runLen-done)
								s0 := xi + done
								subRows := [4][][4]int16{r0[s0 : s0+chunk], r1[s0 : s0+chunk], r2[s0 : s0+chunk], r3[s0 : s0+chunk]}
								do := (dBase + s0) * 4
								if directNormal && src.Opaque {
									simdWriteVertCubicI16Row(dRow[do:do+chunk*4], subRows, tW, chunk, true)
								} else {
									simdWriteVertCubicI16Row(tmp[:chunk*4], subRows, tW, chunk, src.Opaque)
									if blend == BlendNormal {
										simdBlendPremulRow(dRow[do:], tmp[:chunk*4], chunk, opByte)
									} else {
										blendRowRGBA8Mode(dRow[do:], tmp[:chunk*4], chunk, opByte, blend)
									}
								}
							}
							xi = end
							continue
						}
					}
					p0, p1, p2, p3 := r0[xi], r1[xi], r2[xi], r3[xi]
					rv := (int32(p0[0])*w0 + int32(p1[0])*w1 + int32(p2[0])*w2 + int32(p3[0])*w3 + (1 << 19)) >> 20
					gv := (int32(p0[1])*w0 + int32(p1[1])*w1 + int32(p2[1])*w2 + int32(p3[1])*w3 + (1 << 19)) >> 20
					bv := (int32(p0[2])*w0 + int32(p1[2])*w1 + int32(p2[2])*w2 + int32(p3[2])*w3 + (1 << 19)) >> 20
					var a8 uint8
					if src.Opaque {
						a8 = 255
					} else {
						av := (int32(p0[3])*w0 + int32(p1[3])*w1 + int32(p2[3])*w2 + int32(p3[3])*w3 + (1 << 19)) >> 20
						a8 = clampI32Byte(av)
					}
					r8 := min(clampI32Byte(rv), a8)
					g8 := min(clampI32Byte(gv), a8)
					b8 := min(clampI32Byte(bv), a8)
					if opacity < 1 {
						r8 = uint8(div255(uint32(r8) * opByte))
						g8 = uint8(div255(uint32(g8) * opByte))
						b8 = uint8(div255(uint32(b8) * opByte))
						a8 = uint8(div255(uint32(a8) * opByte))
					}
					if a8 != 0 || blend != BlendNormal {
						do := (dBase + xi) * 4
						if blend == BlendNormal && cov == 255 && a8 == 255 {
							binary.LittleEndian.PutUint32(dRow[do:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
						} else {
							blendPixelRGBA8(dRow[do:], r8, g8, b8, a8, cov, blend)
						}
					}
					xi++
				}
				continue
			}
			for off := 0; off < outW; off += tileSize {
				chunk := min(tileSize, outW-off)
				subRows := [4][][4]int16{tRows[0][off : off+chunk], tRows[1][off : off+chunk], tRows[2][off : off+chunk], tRows[3][off : off+chunk]}
				simdWriteVertCubicI16Row(tmp[:chunk*4], subRows, tW, chunk, src.Opaque)
				for i := range chunk {
					xi := off + i
					x := xPlan.dst[xi]
					cov := uint8(255)
					if clipMask != nil {
						cov = clipMask[mRow+(x-tileRect.Min.X)]
						if cov == 0 {
							continue
						}
					}
					so := i * 4
					r8, g8, b8, a8 := tmp[so], tmp[so+1], tmp[so+2], tmp[so+3]
					if opacity < 1 {
						r8 = uint8(div255(uint32(r8) * opByte))
						g8 = uint8(div255(uint32(g8) * opByte))
						b8 = uint8(div255(uint32(b8) * opByte))
						a8 = uint8(div255(uint32(a8) * opByte))
					}
					if a8 == 0 && blend == BlendNormal {
						continue
					}
					do := (x - origin.X) * 4
					if blend == BlendNormal && cov == 255 && a8 == 255 {
						binary.LittleEndian.PutUint32(dRow[do:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
						continue
					}
					blendPixelRGBA8(dRow[do:], r8, g8, b8, a8, cov, blend)
				}
			}
		}
		return true
	}
	if axis90 && fastSrcFixed && fastDstRGBA8 && xPlan.nonNegative && yPlan.nonNegative {
		outW := len(xPlan.dst)
		outH := len(yPlan.dst)
		spanY := xPlan.maxSrc - xPlan.minSrc + 1
		slots := nextPow2(min(spanY, xPlan.maxSrcSpan()))
		slotMask := slots - 1
		need := slots * outH
		if cap(sc.horizU16) < need {
			sc.horizU16 = make([][4]uint16, need)
		}
		horiz := sc.horizU16[:need]
		slotTag := sc.prepareRingSlots(slots)
		op16 := uint32(65536)
		if opacity < 1 {
			op16 = uint32(math.Round(float64(opacity) * 65536.0))
		}
		normalBlend := blend == BlendNormal
		directNormal := clipMask == nil && op16 >= 65536 && normalBlend
		var tapColsBuf [64][][4]uint16
		var tapWBuf [64]uint32
		var dynCols [][][4]uint16
		var dynW []uint32
		var transBuf [tileSize * 8 * 4]byte
		for bx := 0; bx < outW; bx += 8 {
			bw := min(8, outW-bx)
			contiguousBX := xPlan.dst[bx+bw-1]-xPlan.dst[bx]+1 == bw
			for by := 0; by < outH; by += tileSize {
				bh := min(tileSize, outH-by)
				for cx := range bw {
					xi := bx + cx
					xOff := xPlan.tapOff[xi]
					nTaps := xPlan.tapLen[xi]
					xEnd := xOff + nTaps
					for ti := xOff; ti < xEnd; ti++ {
						sy := xPlan.taps[ti].idx
						slot := (sy - xPlan.minSrc) & slotMask
						if slotTag[slot] != sy {
							dstSlot := horiz[slot*outH : (slot+1)*outH]
							if fastSrcRGBA8 {
								resampleRowRGBA8FixedU16(src.Data[sy*src.Stride:], yPlan, dstSlot)
							} else if fastSrcGray1 {
								resampleRowGray1FixedU16(src.Data[sy*src.Stride:], src.invert1Bit, yPlan, dstSlot)
							} else {
								resampleRowGray8FixedU16(src.Data[sy*src.Stride:], yPlan, dstSlot)
							}
							slotTag[slot] = sy
						}
					}
					var tCols [][][4]uint16
					var tW []uint32
					if nTaps <= len(tapColsBuf) {
						tCols = tapColsBuf[:nTaps]
						tW = tapWBuf[:nTaps]
					} else {
						if cap(dynCols) < nTaps {
							dynCols = make([][][4]uint16, nTaps)
							dynW = make([]uint32, nTaps)
						}
						tCols = dynCols[:nTaps]
						tW = dynW[:nTaps]
					}
					for k := range nTaps {
						tap := xPlan.taps[xOff+k]
						slot := (tap.idx - xPlan.minSrc) & slotMask
						tCols[k] = horiz[slot*outH : (slot+1)*outH]
						tW[k] = uint32(tap.wi)
					}
					colOff := cx * 4
					for ly := range bh {
						yi := by + ly
						var r, g, b, a uint32
						if src.Opaque {
							for k := range nTaps {
								q := tCols[k][yi]
								w := tW[k]
								r += uint32(q[0]) * w
								g += uint32(q[1]) * w
								b += uint32(q[2]) * w
							}
							a = 255 << fixedVertShift
						} else {
							for k := range nTaps {
								q := tCols[k][yi]
								w := tW[k]
								r += uint32(q[0]) * w
								g += uint32(q[1]) * w
								b += uint32(q[2]) * w
								a += uint32(q[3]) * w
							}
						}
						var px uint32
						if op16 >= 65536 {
							px = ((r + fixedVertHalf) >> fixedVertShift) | (((g + fixedVertHalf) >> fixedVertShift) << 8) | (((b + fixedVertHalf) >> fixedVertShift) << 16) | (((a + fixedVertHalf) >> fixedVertShift) << 24)
						} else {
							op64 := uint64(op16)
							r8 := (uint64((r+(1<<13))>>14)*op64 + (1 << 23)) >> 24
							g8 := (uint64((g+(1<<13))>>14)*op64 + (1 << 23)) >> 24
							b8 := (uint64((b+(1<<13))>>14)*op64 + (1 << 23)) >> 24
							a8 := (uint64((a+(1<<13))>>14)*op64 + (1 << 23)) >> 24
							px = uint32(r8 | g8<<8 | b8<<16 | a8<<24)
						}
						binary.LittleEndian.PutUint32(transBuf[ly*32+colOff:], px)
					}
				}
				if directNormal && contiguousBX {
					dx0 := (xPlan.dst[bx] - origin.X) * 4
					rowBytes := bw * 4
					if src.Opaque {
						for ly := range bh {
							dOff := (yPlan.dst[by+ly]-origin.Y)*target.Stride + dx0
							copy(target.Data[dOff:dOff+rowBytes], transBuf[ly*32:ly*32+rowBytes])
						}
					} else {
						for ly := range bh {
							dOff := (yPlan.dst[by+ly]-origin.Y)*target.Stride + dx0
							blendPremulRowRGBA8SWAR(target.Data[dOff:dOff+rowBytes], transBuf[ly*32:ly*32+rowBytes], bw)
						}
					}
					continue
				}
				for ly := range bh {
					y := yPlan.dst[by+ly]
					dRow := target.Data[(y-origin.Y)*target.Stride:]
					mRow := (y - tileRect.Min.Y) * tw
					bOff := ly * 32
					for cx := range bw {
						x := xPlan.dst[bx+cx]
						cov := uint8(255)
						if clipMask != nil {
							cov = clipMask[mRow+(x-tileRect.Min.X)]
							if cov == 0 {
								continue
							}
						}
						so := bOff + cx*4
						r8, g8, b8, a8 := transBuf[so], transBuf[so+1], transBuf[so+2], transBuf[so+3]
						if a8 == 0 && normalBlend {
							continue
						}
						do := (x - origin.X) * 4
						if normalBlend && cov == 255 && a8 == 255 {
							binary.LittleEndian.PutUint32(dRow[do:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
							continue
						}
						blendPixelRGBA8(dRow[do:], r8, g8, b8, a8, cov, blend)
					}
				}
			}
		}
		return true
	}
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
	needHoriz := slots * outW
	if cap(sc.horiz) < needHoriz {
		sc.horiz = make([]Color, needHoriz)
	}
	horiz := sc.horiz[:needHoriz]
	slotTag := sc.prepareRingSlots(slots)
	var tapRows [64][]Color
	var tapW [64]float32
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

// drawAxisAlignedMask 对0°/90°/180°/270°轴对齐纯色Alpha8掩码复用帧预编译计划执行16位定点两趟可分离染色与合成
// 入参: img 掩码图像冷数据, blend 混合模式, target 目标表面, origin 目标原点, tileRect 瓦片矩形, clipRect 绘制裁剪矩形, clipMask 可选裁剪掩码, solidCol 预计算纯色
// 返回: bool 是否命中并完成可分离快路径
func drawAxisAlignedMask(img *compiledImageData, blend BlendMode, target *Surface, origin image.Point, tileRect, clipRect image.Rectangle, clipMask []byte, solidCol Color) bool {
	if target.Format != PixelRGBA8Premul || !target.Space.IsSRGB() {
		return false
	}
	mask := img.surface
	if mask == nil || mask.Format != PixelAlpha8 || mask.Width <= 0 || mask.Height <= 0 {
		return false
	}
	px := solidCol.ToRGBA8()
	if px.A == 0 && blend == BlendNormal {
		return true
	}
	var axis0, axis90 bool
	var xPlanVal, yPlanVal axisPlan
	var xPlan, yPlan *axisPlan
	sc := imageTileScratchPool.Get().(*imageTileScratch)
	defer releaseImageTileScratch(sc)
	if pre := img.imgPlan; pre != nil {
		var okX, okY bool
		xPlanVal, okX = sliceAxisPlan(&pre.xPlan, clipRect.Min.X, clipRect.Max.X)
		if !okX {
			return true
		}
		yPlanVal, okY = sliceAxisPlan(&pre.yPlan, clipRect.Min.Y, clipRect.Max.Y)
		if !okY {
			return true
		}
		axis0, axis90 = pre.axis0, pre.axis90
		xPlan, yPlan = &xPlanVal, &yPlanVal
	} else {
		inv := img.invMatrix
		if !inv.IsAffine() {
			return false
		}
		axis0 = math.Abs(inv[1]) <= 1e-12 && math.Abs(inv[3]) <= 1e-12
		axis90 = !axis0 && math.Abs(inv[0]) <= 1e-12 && math.Abs(inv[4]) <= 1e-12
		if !axis0 && !axis90 {
			return false
		}
		dstW, dstH := img.dstRect.Width(), img.dstRect.Height()
		if dstW <= 0 || dstH <= 0 {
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
		boxU := img.filter == FilterAuto && scaleU > 1.0+1e-6
		boxV := img.filter == FilterAuto && scaleV > 1.0+1e-6
		baseFilter := img.filter
		if baseFilter == FilterAuto {
			baseFilter = FilterBilinear
		}
		if axis0 {
			buildAxisPlanInto(&sc.xPlan, clipRect.Min.X, clipRect.Max.X, img.dstRect.Min.X, dstW, mask.Width, inv[0], inv[2], baseFilter, boxU, scaleU)
			if len(sc.xPlan.dst) == 0 {
				return true
			}
			buildAxisPlanInto(&sc.yPlan, clipRect.Min.Y, clipRect.Max.Y, img.dstRect.Min.Y, dstH, mask.Height, inv[4], inv[5], baseFilter, boxV, scaleV)
			if len(sc.yPlan.dst) == 0 {
				return true
			}
		} else {
			buildAxisPlanInto(&sc.yPlan, clipRect.Min.Y, clipRect.Max.Y, img.dstRect.Min.X, dstW, mask.Width, inv[1], inv[2], baseFilter, boxU, scaleU)
			if len(sc.yPlan.dst) == 0 {
				return true
			}
			buildAxisPlanInto(&sc.xPlan, clipRect.Min.X, clipRect.Max.X, img.dstRect.Min.Y, dstH, mask.Height, inv[3], inv[5], baseFilter, boxV, scaleV)
			if len(sc.xPlan.dst) == 0 {
				return true
			}
		}
		xPlan = &sc.xPlan
		yPlan = &sc.yPlan
	}
	tw := tileRect.Dx()
	if axis0 && xPlan.nonNegative && yPlan.nonNegative {
		outW := len(xPlan.dst)
		spanY := yPlan.maxSrc - yPlan.minSrc + 1
		slots := nextPow2(min(spanY, yPlan.maxSrcSpan()))
		slotMask := slots - 1
		need := slots * outW
		if cap(sc.horizU16) < need {
			sc.horizU16 = make([][4]uint16, need)
		}
		horiz := sc.horizU16[:need]
		slotTag := sc.prepareRingSlots(slots)
		var tapRows [64][][4]uint16
		var tapW [64]uint32
		var maskRowBuf [256]byte
		var maskRow []byte
		if outW <= len(maskRowBuf) {
			maskRow = maskRowBuf[:outW]
		} else {
			maskRow = make([]byte, outW)
		}
		contig := outW > 0 && xPlan.dst[outW-1]-xPlan.dst[0] == outW-1
		dstX0 := 0
		if contig {
			dstX0 = xPlan.dst[0]
		}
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
					resampleRowGray8FixedU16(sRow, xPlan, hRow)
					slotTag[slot] = sy
				}
			}
			useStack := nTaps <= len(tapRows)
			if useStack {
				for k := range nTaps {
					tap := yPlan.taps[yOff+k]
					slot := (tap.idx - yPlan.minSrc) & slotMask
					tapRows[k] = horiz[slot*outW : (slot+1)*outW]
					tapW[k] = uint32(tap.wi)
				}
				simdWriteVertFixedGray8Row(maskRow, tapRows[:nTaps], tapW[:nTaps], nTaps, outW)
			} else {
				for xi := range outW {
					var av uint32
					for ti := yOff; ti < yEnd; ti++ {
						tap := yPlan.taps[ti]
						slot := (tap.idx - yPlan.minSrc) & slotMask
						av += uint32(horiz[slot*outW+xi][0]) * uint32(tap.wi)
					}
					maskRow[xi] = uint8((av + fixedVertHalf) >> fixedVertShift)
				}
			}
			dy := y - origin.Y
			dRow := target.Data[dy*target.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			if contig && blend == BlendNormal {
				if clipMask != nil {
					cRow := clipMask[mRow+(dstX0-tileRect.Min.X) : mRow+(dstX0-tileRect.Min.X)+outW]
					xi := 0
					for ; xi+8 <= outW; xi += 8 {
						cv := binary.LittleEndian.Uint64(cRow[xi:])
						if cv == ^uint64(0) {
							continue
						}
						if cv == 0 {
							binary.LittleEndian.PutUint64(maskRow[xi:], 0)
							continue
						}
						for k := range 8 {
							c := cRow[xi+k]
							if c == 0 {
								maskRow[xi+k] = 0
							} else if c < 255 {
								maskRow[xi+k] = uint8(div255(uint32(maskRow[xi+k]) * uint32(c)))
							}
						}
					}
					for ; xi < outW; xi++ {
						c := cRow[xi]
						if c == 0 {
							maskRow[xi] = 0
						} else if c < 255 {
							maskRow[xi] = uint8(div255(uint32(maskRow[xi]) * uint32(c)))
						}
					}
				}
				dOff := (dstX0 - origin.X) * 4
				if px.A == 255 {
					simdBlitGlyphRectSolid(dRow[dOff:], target.Stride, maskRow, outW, px.R, px.G, px.B, outW, 1, target.Opaque)
				} else {
					simdBlitGlyphRectAlpha(dRow[dOff:], target.Stride, maskRow, outW, px.R, px.G, px.B, px.A, outW, 1)
				}
				continue
			}
			for xi, x := range xPlan.dst {
				m8 := uint32(maskRow[xi])
				if m8 == 0 {
					continue
				}
				if clipMask != nil {
					cov := uint32(clipMask[mRow+(x-tileRect.Min.X)])
					if cov == 0 {
						continue
					}
					if cov < 255 {
						m8 = div255(m8 * cov)
						if m8 == 0 {
							continue
						}
					}
				}
				blendPixelRGBA8(dRow[(x-origin.X)*4:], px.R, px.G, px.B, px.A, uint8(m8), blend)
			}
		}
		return true
	}
	var tapRows [64][]float32
	var tapW [64]float32
	if axis90 {
		outH := len(yPlan.dst)
		spanY := xPlan.maxSrc - xPlan.minSrc + 1
		slots := nextPow2(min(spanY, xPlan.maxSrcSpan()))
		slotMask := slots - 1
		need := slots * outH
		if cap(sc.maskF32) < need {
			sc.maskF32 = make([]float32, need)
		}
		horiz := sc.maskF32[:need]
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
	if cap(sc.maskF32) < need {
		sc.maskF32 = make([]float32, need)
	}
	horiz := sc.maskF32[:need]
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

// release 归还预编译图像计划自有的池化mipmap表面与复用采样计划切片
func (p *compiledImagePlan) release() {
	if p == nil {
		return
	}
	if p.ownedSrc && p.src != nil {
		p.src.Release()
	}
	p.src = nil
	p.ownedSrc = false
	trimAxisPlan(&p.xPlan)
	trimAxisPlan(&p.yPlan)
	compiledImagePlanPool.Put(p)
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
