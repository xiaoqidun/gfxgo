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
	"image"
	"math"
)

// MaskMode 定义柔边蒙版通道提取方式（支持Alpha与亮度通道）
type MaskMode uint8

// 软蒙版通道模式枚举
const (
	MaskAlpha MaskMode = iota
	MaskLuminosity
)

// SoftMask 描述任意矢量场景或像素表面构成的柔边透明蒙版
type SoftMask struct {
	Scene    *Scene
	Surface  *Surface
	Bounds   Rect
	Matrix   Matrix
	Mode     MaskMode
	Backdrop Color
	Transfer func(float32) float32
}

// Filter 定义可插拔图层像素后处理与背景滤镜Interface
type Filter interface {
	Apply(ctx context.Context, src *Surface) (*Surface, error)
}

// LayerSpec 配置统一合成图层的裁剪、不透明度、混合模式、隔离/挖空、软蒙版与滤镜挂点
type LayerSpec struct {
	Clip           Path
	ClipRule       FillRule
	Opacity        *float32
	Blend          BlendMode
	Isolated       bool
	Knockout       bool
	Mask           *SoftMask
	Filter         Filter
	BackdropFilter Filter
	Bounds         *Rect
}

// knockoutState 保存挖空图层执行期间的初始背景与逐像素累计形状覆盖率
type knockoutState struct {
	isolated bool
	origin   image.Point
	width    int
	backdrop *Surface
	shape    []float32
}

// shapeTracker 记录挖空组内非挖空子图层的逐像素累计形状覆盖率
type shapeTracker struct {
	origin image.Point
	width  int
	shape  []float32
}

// effectiveOpacity 返回归一化后的图层透明度（未指定时为1）
// 返回: float32 有效透明度[0,1]
func (l LayerSpec) effectiveOpacity() float32 {
	if l.Opacity == nil {
		return 1
	}
	return clampUnit32(*l.Opacity)
}

// needsOffscreen 判断图层是否必须分配离屏隔离表面进行合成
// 返回: bool 是否需要离屏合成
func (l LayerSpec) needsOffscreen() bool {
	return l.effectiveOpacity() < 1 || l.Blend != BlendNormal || l.Isolated || l.Knockout || l.Mask != nil || l.Filter != nil || l.BackdropFilter != nil
}

// record 按并集概率规则累加单个像素在子图层内的累计形状覆盖率
// 入参: x 设备X, y 设备Y, shape 当前图元形状覆盖率[0,1]
func (t *shapeTracker) record(x, y int, shape float32) {
	if shape <= 0 {
		return
	}
	idx := (y-t.origin.Y)*t.width + (x - t.origin.X)
	cur := t.shape[idx]
	t.shape[idx] = cur + shape - cur*shape
}

// renderSoftMask 将SoftMask配置的矢量Scene或位图Surface按图层矩阵与Bounds渲染至当前瓦片区域
// 入参: b 预算跟踪器, mask 软蒙版配置, mat 图层矩阵, tileRect 瓦片矩形
// 返回: *Surface 与瓦片同尺寸的蒙版表面, *tileRGBABuf 若来自复用池则返回缓冲指针, int64 记账内存字节数, error 预算或渲染错误
func renderSoftMask(b *budget, mask *SoftMask, mat Matrix, tileRect image.Rectangle) (*Surface, *tileRGBABuf, int64, error) {
	if mask == nil || (mask.Scene == nil && mask.Surface == nil) {
		return nil, nil, 0, nil
	}
	surf, ownBuf, memBytes, err := allocTileOffscreen(b, tileRect, PixelRGBA8Premul, SRGB())
	if err != nil {
		return nil, nil, 0, err
	}
	if mask.Backdrop.A > 0 {
		surf.Clear(mask.Backdrop)
	}
	if mask.Scene != nil {
		m := Translate(-float64(tileRect.Min.X), -float64(tileRect.Min.Y)).Mul(mat.Mul(normalizeMatrix(mask.Matrix)))
		if err := Render(b.ctx, mask.Scene, surf, RenderOptions{Transform: m, ColorSpace: SRGB(), Workers: 1, Limits: b.limits}); err != nil {
			if ownBuf != nil {
				tileRGBAPool.Put(ownBuf)
			}
			b.releaseMemory(memBytes)
			return nil, nil, 0, err
		}
		return surf, ownBuf, memBytes, nil
	}
	src := mask.Surface
	if !src.valid() {
		return surf, ownBuf, memBytes, nil
	}
	bounds := mask.Bounds
	if bounds.Empty() {
		bounds = RectXYWH(0, 0, float64(src.Width), float64(src.Height))
	}
	totalMat := mat.Mul(normalizeMatrix(mask.Matrix))
	inv, ok := totalMat.Invert()
	if !ok {
		return surf, ownBuf, memBytes, nil
	}
	sxToPix := float64(src.Width) / bounds.Width()
	syToPix := float64(src.Height) / bounds.Height()
	scaleX := math.Hypot(inv[0], inv[3]) * sxToPix
	scaleY := math.Hypot(inv[1], inv[4]) * syToPix
	for y := tileRect.Min.Y; y < tileRect.Max.Y; y++ {
		dy := y - tileRect.Min.Y
		for x := tileRect.Min.X; x < tileRect.Max.X; x++ {
			lp := inv.TransformPoint(Point{X: float64(x) + 0.5, Y: float64(y) + 0.5})
			if lp.X < bounds.Min.X || lp.X > bounds.Max.X || lp.Y < bounds.Min.Y || lp.Y > bounds.Max.Y {
				continue
			}
			u := (lp.X - bounds.Min.X) * sxToPix
			v := (lp.Y - bounds.Min.Y) * syToPix
			pm := sampleSurfacePremul(src, u, v, FilterBilinear, SpreadPad, scaleX, scaleY)
			if pm.A <= 1e-6 {
				continue
			}
			writeBlendedPremulPixelInSpace(surf, x-tileRect.Min.X, dy, pm, src.Space, 255, BlendNormal)
		}
	}
	return surf, ownBuf, memBytes, nil
}

// applyBackdropFilter 截取父表面背景区域执行背景滤镜并按图层裁剪与蒙版写回父表面
// 入参: b 预算跟踪器, filter 背景滤镜, dst 父表面, dstOrigin 父表面原点, offRect 背景区域, tileRect 瓦片矩形, clipRect 裁剪区域, softMask 可选软蒙版表面, maskSpec 可选软蒙版参数, clipMask 可选裁剪掩码
// 返回: error 内存限额或滤镜错误
func applyBackdropFilter(b *budget, filter Filter, dst *Surface, dstOrigin image.Point, offRect, tileRect, clipRect image.Rectangle, softMask *Surface, maskSpec *SoftMask, clipMask []byte) error {
	w, h := offRect.Dx(), offRect.Dy()
	memBytes := int64(w) * int64(h) * int64(dst.Format.BytesPerPixel())
	if err := b.addMemory(memBytes); err != nil {
		return err
	}
	defer b.releaseMemory(memBytes)
	backdrop, err := NewSurface(w, h, dst.Format, dst.Space)
	if err != nil {
		return err
	}
	copySurfaceRegion(backdrop, dst, offRect, dstOrigin)
	filtered, err := filter.Apply(b.ctx, backdrop)
	if err != nil || filtered == nil {
		return err
	}
	compositeOffscreen(filtered, offRect.Min, dst, dstOrigin, tileRect, clipRect, 1, BlendSrc, softMask, maskSpec, clipMask)
	return nil
}

// compositeOffscreen 将瓦片离屏图层表面按透明度、软蒙版、裁剪掩码与混合模式合入父表面
// 入参: src 离屏表面, srcOrigin 离屏表面原点, dst 父表面, dstOrigin 父表面原点, tileRect 瓦片矩形, clipRect 有效裁剪区域, opacity 图层透明度, mode 混合模式, softMask 可选软蒙版表面, maskSpec 可选软蒙版参数, clipMask 可选裁剪掩码
func compositeOffscreen(src *Surface, srcOrigin image.Point, dst *Surface, dstOrigin image.Point, tileRect, clipRect image.Rectangle, opacity float32, mode BlendMode, softMask *Surface, maskSpec *SoftMask, clipMask []byte) {
	if opacity <= 0 {
		return
	}
	tw := tileRect.Dx()
	if src.Format == PixelRGBA8Premul && dst.Format == PixelRGBA8Premul && src.Space.IsSRGB() && dst.Space.IsSRGB() && softMask == nil && mode == BlendNormal {
		opByte := uint32(clampByte(float64(opacity) * 255.0))
		if opByte == 0 {
			return
		}
		if clipMask == nil {
			n := clipRect.Dx() * 4
			if n <= 0 {
				return
			}
			const mask64 = uint64(0x00FF00FF00FF00FF)
			const bias64 = uint64(0x0080008000800080)
			srcXOff := (clipRect.Min.X - srcOrigin.X) * 4
			dstXOff := (clipRect.Min.X - dstOrigin.X) * 4
			if opByte == 255 {
				for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
					sPix := src.Data[(y-srcOrigin.Y)*src.Stride+srcXOff:]
					dPix := dst.Data[(y-dstOrigin.Y)*dst.Stride+dstXOff:]
					_ = sPix[n-1]
					_ = dPix[n-1]
					i := 0
					for ; i+8 <= n; i += 8 {
						s64 := binary.LittleEndian.Uint64(sPix[i:])
						if s64 == 0 {
							continue
						}
						if s64&0xFF000000FF000000 == 0xFF000000FF000000 {
							binary.LittleEndian.PutUint64(dPix[i:], s64)
							continue
						}
						s0 := uint32(s64)
						s1 := uint32(s64 >> 32)
						if s0 == s1 {
							sa := s0 >> 24
							if sa == 0 {
								continue
							}
							sr, sg, sb := s0&0xFF, (s0>>8)&0xFF, (s0>>16)&0xFF
							if sr <= sa && sg <= sa && sb <= sa {
								inv64 := uint64(255 - sa)
								srcRB := uint64(sr | sb<<16)
								srcGA := uint64(sg | sa<<16)
								srcRB64 := srcRB | srcRB<<32
								srcGA64 := srcGA | srcGA<<32
								d := binary.LittleEndian.Uint64(dPix[i:])
								rb := (d&mask64)*inv64 + bias64
								rb = ((rb + ((rb >> 8) & mask64)) >> 8) & mask64
								ga := ((d>>8)&mask64)*inv64 + bias64
								ga = ((ga + ((ga >> 8) & mask64)) >> 8) & mask64
								binary.LittleEndian.PutUint64(dPix[i:], (srcRB64+rb)|((srcGA64+ga)<<8))
								continue
							}
						}
						blendPackedPremulRGBA8(dPix[i:], s0, 255)
						blendPackedPremulRGBA8(dPix[i+4:], s1, 255)
					}
					if i < n {
						blendPackedPremulRGBA8(dPix[i:], binary.LittleEndian.Uint32(sPix[i:]), 255)
					}
				}
				return
			}
			for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
				sPix := src.Data[(y-srcOrigin.Y)*src.Stride+srcXOff:]
				dPix := dst.Data[(y-dstOrigin.Y)*dst.Stride+dstXOff:]
				_ = sPix[n-1]
				_ = dPix[n-1]
				i := 0
				for ; i+8 <= n; i += 8 {
					s64 := binary.LittleEndian.Uint64(sPix[i:])
					if s64 == 0 {
						continue
					}
					s0 := uint32(s64)
					s1 := uint32(s64 >> 32)
					if s0 == s1 {
						psa := div255((s0 >> 24) * opByte)
						if psa == 0 {
							continue
						}
						psr := div255((s0 & 0xFF) * opByte)
						psg := div255(((s0 >> 8) & 0xFF) * opByte)
						psb := div255(((s0 >> 16) & 0xFF) * opByte)
						if psr <= psa && psg <= psa && psb <= psa {
							inv64 := uint64(255 - psa)
							srcRB := uint64(psr | psb<<16)
							srcGA := uint64(psg | psa<<16)
							srcRB64 := srcRB | srcRB<<32
							srcGA64 := srcGA | srcGA<<32
							d := binary.LittleEndian.Uint64(dPix[i:])
							rb := (d&mask64)*inv64 + bias64
							rb = ((rb + ((rb >> 8) & mask64)) >> 8) & mask64
							ga := ((d>>8)&mask64)*inv64 + bias64
							ga = ((ga + ((ga >> 8) & mask64)) >> 8) & mask64
							binary.LittleEndian.PutUint64(dPix[i:], (srcRB64+rb)|((srcGA64+ga)<<8))
							continue
						}
					}
					blendPackedPremulRGBA8(dPix[i:], s0, opByte)
					blendPackedPremulRGBA8(dPix[i+4:], s1, opByte)
				}
				if i < n {
					blendPackedPremulRGBA8(dPix[i:], binary.LittleEndian.Uint32(sPix[i:]), opByte)
				}
			}
			return
		}
		for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
			sy := y - srcOrigin.Y
			dy := y - dstOrigin.Y
			sRow := src.Data[sy*src.Stride:]
			dRow := dst.Data[dy*dst.Stride:]
			mRow := (y - tileRect.Min.Y) * tw
			for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
				so := (x - srcOrigin.X) * 4
				s := binary.LittleEndian.Uint32(sRow[so:])
				if s>>24 == 0 {
					continue
				}
				cov := uint32(clipMask[mRow+(x-tileRect.Min.X)])
				if cov == 0 {
					continue
				}
				scale := opByte
				if cov < 255 {
					scale = div255(scale * cov)
					if scale == 0 {
						continue
					}
				}
				blendPackedPremulRGBA8(dRow[(x-dstOrigin.X)*4:], s, scale)
			}
		}
		return
	}
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		sy := y - srcOrigin.Y
		dy := y - dstOrigin.Y
		mRow := (y - tileRect.Min.Y) * tw
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			sx := x - srcOrigin.X
			cov := uint8(255)
			if clipMask != nil {
				cov = clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
			}
			pm := src.PixelPremulAt(sx, sy)
			if pm.A <= 0 && mode == BlendNormal {
				continue
			}
			factor := opacity * sampleSoftMaskFactor(softMask, maskSpec, tileRect, x, y)
			if factor <= 0 && mode == BlendNormal {
				continue
			}
			if factor < 1 {
				pm.R *= factor
				pm.G *= factor
				pm.B *= factor
				pm.A *= factor
			}
			writeBlendedPremulPixelInSpace(dst, x-dstOrigin.X, dy, pm, src.Space, cov, mode)
		}
	}
}

// blendPackedPremulRGBA8 将打包小端预乘RGBA8像素按缩放因子scale[1..255]无除法SWAR合成至目标像素
// 入参: dst 目标四字节起始切片, s 打包源预乘像素, scale 缩放因子[1..255]
func blendPackedPremulRGBA8(dst []byte, s, scale uint32) {
	sa := s >> 24
	if sa == 0 {
		return
	}
	sr, sg, sb := s&0xFF, (s>>8)&0xFF, (s>>16)&0xFF
	if scale == 255 {
		if sa == 255 {
			binary.LittleEndian.PutUint32(dst, s)
			return
		}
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
		return
	}
	psa := div255(sa * scale)
	if psa == 0 {
		return
	}
	psr := div255(sr * scale)
	psg := div255(sg * scale)
	psb := div255(sb * scale)
	inv := 255 - psa
	if psr <= psa && psg <= psa && psb <= psa {
		d := binary.LittleEndian.Uint32(dst)
		rb := (d&0x00FF00FF)*inv + 0x00800080
		rb = ((rb + ((rb >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF
		ga := ((d>>8)&0x00FF00FF)*inv + 0x00800080
		ga = ((ga + ((ga >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF
		binary.LittleEndian.PutUint32(dst, ((psr|psb<<16)+rb)|(((psg|psa<<16)+ga)<<8))
		return
	}
	dst[0] = uint8(min(255, psr+div255(uint32(dst[0])*inv)))
	dst[1] = uint8(min(255, psg+div255(uint32(dst[1])*inv)))
	dst[2] = uint8(min(255, psb+div255(uint32(dst[2])*inv)))
	dst[3] = uint8(min(255, psa+div255(uint32(dst[3])*inv)))
}

// copySurfaceRegion 将源表面指定设备矩形区域内的预乘像素复制到目标表面
// 入参: dst 目标表面, src 源表面, rect 待复制设备矩形, srcOrigin 源表面设备原点
func copySurfaceRegion(dst, src *Surface, rect image.Rectangle, srcOrigin image.Point) {
	w, h := rect.Dx(), rect.Dy()
	if dst.Format == PixelRGBA8Premul && src.Format == PixelRGBA8Premul && dst.Space == src.Space {
		bytesLen := w * 4
		for y := range h {
			sy := rect.Min.Y + y - srcOrigin.Y
			so := sy*src.Stride + (rect.Min.X-srcOrigin.X)*4
			do := y * dst.Stride
			copy(dst.Data[do:do+bytesLen], src.Data[so:so+bytesLen])
		}
		return
	}
	for y := range h {
		sy := rect.Min.Y + y - srcOrigin.Y
		for x := range w {
			dst.SetPixelPremul(x, y, src.PixelPremulAt(rect.Min.X+x-srcOrigin.X, sy))
		}
	}
}

// sampleSoftMaskFactor 计算单个设备像素处的软蒙版调制系数
// 入参: softMask 软蒙版表面, maskSpec 软蒙版配置, tileRect 瓦片矩形, x 设备X, y 设备Y
// 返回: float32 调制因子[0,1]
func sampleSoftMaskFactor(softMask *Surface, maskSpec *SoftMask, tileRect image.Rectangle, x, y int) float32 {
	if softMask == nil || maskSpec == nil {
		return 1
	}
	mp := softMask.PixelPremulAt(x-tileRect.Min.X, y-tileRect.Min.Y)
	var mv float32
	if maskSpec.Mode == MaskLuminosity {
		mv = 0.2126*mp.R + 0.7152*mp.G + 0.0722*mp.B
	} else {
		mv = mp.A
	}
	if maskSpec.Transfer != nil {
		mv = clampUnit32(maskSpec.Transfer(mv))
	}
	return mv
}

// writeKnockoutPremulPixel 按挖空语义将单元素满形状预乘色与形状覆盖率合成到挖空组目标表面
// 入参: ks 挖空状态, target 挖空组离屏表面, dstX 表面内X, dstY 表面内Y, pm 满形状预乘源色, srcSpace 源色彩空间, shape 形状覆盖率[0,1], mode 混合模式
func writeKnockoutPremulPixel(ks *knockoutState, target *Surface, dstX, dstY int, pm Color, srcSpace ColorSpace, shape float32, mode BlendMode) {
	if shape <= 0 {
		return
	}
	if shape > 1 {
		shape = 1
	}
	var r Color
	if !ks.isolated && ks.backdrop != nil {
		b0 := ks.backdrop.PixelPremulAt(dstX, dstY)
		r = blendPremulInSpace(pm, b0, srcSpace, target.Space, mode)
	} else if srcSpace != target.Space {
		r = blendPremulInSpace(pm, Transparent, srcSpace, target.Space, BlendSrc)
	} else {
		r = pm
	}
	prev := target.PixelPremulAt(dstX, dstY)
	inv := 1 - shape
	target.SetPixelPremul(dstX, dstY, Color{
		R: prev.R*inv + r.R*shape,
		G: prev.G*inv + r.G*shape,
		B: prev.B*inv + r.B*shape,
		A: prev.A*inv + r.A*shape,
	})
	idx := dstY*ks.width + dstX
	ks.shape[idx] = ks.shape[idx] + shape - ks.shape[idx]*shape
}

// compositeIntoKnockout 将挖空组内的直接子图层按其形状覆盖率与透明度挖空合入父挖空组
// 入参: src 子图层离屏表面, offRect 子图层区域, childShape 子图层累计形状, childKS 子图层若为挖空组时的状态, parentKS 父挖空组状态, dst 父挖空组表面, tileRect 瓦片矩形, clipRect 有效裁剪区, opacity 子图层透明度, mode 混合模式, softMask 可选软蒙版, maskSpec 软蒙版配置, clipMask 裁剪掩码
func compositeIntoKnockout(src *Surface, offRect image.Rectangle, childShape []float32, childKS, parentKS *knockoutState, dst *Surface, tileRect, clipRect image.Rectangle, opacity float32, mode BlendMode, softMask *Surface, maskSpec *SoftMask, clipMask []byte) {
	if opacity <= 0 || len(childShape) == 0 {
		return
	}
	tw := tileRect.Dx()
	ow := offRect.Dx()
	const inv255 = float32(1.0 / 255.0)
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		sy := y - offRect.Min.Y
		dy := y - parentKS.origin.Y
		mRow := (y - tileRect.Min.Y) * tw
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			sx := x - offRect.Min.X
			rawShape := childShape[sy*ow+sx]
			if rawShape <= 1e-6 {
				continue
			}
			clipFactor := float32(1)
			if clipMask != nil {
				cov := clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
				clipFactor = float32(cov) * inv255
			}
			maskFactor := sampleSoftMaskFactor(softMask, maskSpec, tileRect, x, y)
			effShape := rawShape * clipFactor
			if effShape <= 1e-6 {
				continue
			}
			pm := src.PixelPremulAt(sx, sy)
			if childKS != nil && !childKS.isolated && childKS.backdrop != nil {
				b0 := childKS.backdrop.PixelPremulAt(sx, sy)
				inv := 1 - rawShape
				pm = Color{
					R: max(pm.R-b0.R*inv, 0),
					G: max(pm.G-b0.G*inv, 0),
					B: max(pm.B-b0.B*inv, 0),
					A: clampUnit32(pm.A - b0.A*inv),
				}
			}
			scale := opacity * maskFactor / rawShape
			pm.R = min(pm.R*scale, 1)
			pm.G = min(pm.G*scale, 1)
			pm.B = min(pm.B*scale, 1)
			pm.A = clampUnit32(pm.A * scale)
			writeKnockoutPremulPixel(parentKS, dst, x-parentKS.origin.X, dy, pm, src.Space, effShape, mode)
		}
	}
}

// compositeNonIsolatedKnockout 将非隔离挖空组按累计形状、初始背景、透明度与混合模式写回父表面
// 入参: src 挖空组结果表面, offRect 离屏区域, ks 挖空组状态, dst 父表面, dstOrigin 父表面原点, tileRect 瓦片矩形, clipRect 裁剪区域, opacity 组透明度, mode 组混合模式, softMask 可选软蒙版, maskSpec 软蒙版配置, clipMask 裁剪掩码
func compositeNonIsolatedKnockout(src *Surface, offRect image.Rectangle, ks *knockoutState, dst *Surface, dstOrigin image.Point, tileRect, clipRect image.Rectangle, opacity float32, mode BlendMode, softMask *Surface, maskSpec *SoftMask, clipMask []byte) {
	if opacity <= 0 || ks.backdrop == nil {
		return
	}
	tw := tileRect.Dx()
	ow := offRect.Dx()
	const inv255 = float32(1.0 / 255.0)
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		sy := y - offRect.Min.Y
		dy := y - dstOrigin.Y
		mRow := (y - tileRect.Min.Y) * tw
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			sx := x - offRect.Min.X
			fg := ks.shape[sy*ow+sx]
			if fg <= 1e-6 {
				continue
			}
			cov := uint8(255)
			if clipMask != nil {
				cov = clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
			}
			maskFactor := sampleSoftMaskFactor(softMask, maskSpec, tileRect, x, y)
			m := opacity * maskFactor * float32(cov) * inv255
			if m <= 0 {
				continue
			}
			cg := src.PixelPremulAt(sx, sy)
			b0 := ks.backdrop.PixelPremulAt(sx, sy)
			dx := x - dstOrigin.X
			if mode == BlendNormal {
				if m >= 1-1e-6 {
					dst.SetPixelPremul(dx, dy, cg)
					continue
				}
				inv := 1 - m
				dst.SetPixelPremul(dx, dy, Color{
					R: b0.R*inv + cg.R*m,
					G: b0.G*inv + cg.G*m,
					B: b0.B*inv + cg.B*m,
					A: b0.A*inv + cg.A*m,
				})
				continue
			}
			invFg := 1 - fg
			net := Color{
				R: max(cg.R-b0.R*invFg, 0),
				G: max(cg.G-b0.G*invFg, 0),
				B: max(cg.B-b0.B*invFg, 0),
				A: clampUnit32(cg.A - b0.A*invFg),
			}
			net.R *= m
			net.G *= m
			net.B *= m
			net.A *= m
			writeBlendedPremulPixelInSpace(dst, dx, dy, net, src.Space, 255, mode)
		}
	}
}

// mergeChildShape 将弹出子图层的累计形状合并回父形状跟踪器
// 入参: parent 父形状跟踪器, childShape 子图层形状数组, offRect 子图层区域, tileRect 瓦片矩形, clipRect 裁剪区域, softMask 可选软蒙版, maskSpec 软蒙版配置, clipMask 裁剪掩码
func mergeChildShape(parent *shapeTracker, childShape []float32, offRect, tileRect, clipRect image.Rectangle, softMask *Surface, maskSpec *SoftMask, clipMask []byte) {
	if len(childShape) == 0 {
		return
	}
	tw := tileRect.Dx()
	ow := offRect.Dx()
	const inv255 = float32(1.0 / 255.0)
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		sy := y - offRect.Min.Y
		mRow := (y - tileRect.Min.Y) * tw
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			sx := x - offRect.Min.X
			f := childShape[sy*ow+sx]
			if f <= 0 {
				continue
			}
			if clipMask != nil {
				f *= float32(clipMask[mRow+(x-tileRect.Min.X)]) * inv255
			}
			if softMask != nil && maskSpec != nil {
				f *= sampleSoftMaskFactor(softMask, maskSpec, tileRect, x, y)
			}
			parent.record(x, y, f)
		}
	}
}
