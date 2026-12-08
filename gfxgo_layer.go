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
	MaskLuminosityBT601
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

// LocalFilter 标识具有有限邻域半径的图层滤镜，半径为0表示逐像素点滤镜，可参与多核瓦片并发
type LocalFilter interface {
	Filter
	FilterMargin() int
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

// nonIsolatedGroup 保存非隔离非挖空透明组的初始背景及按需累计的组不透明度
type nonIsolatedGroup struct {
	origin   image.Point
	width    int
	backdrop *Surface
	alpha    []float32
}

// isPointFilter 判断滤镜是否为空或无邻域依赖的逐像素点滤镜
// 入参: f 滤镜对象
// 返回: bool 是否为点滤镜或空
func isPointFilter(f Filter) bool {
	if f == nil {
		return true
	}
	lf, ok := f.(LocalFilter)
	return ok && lf.FilterMargin() == 0
}

// recordAlpha 按并集概率规则累加单个像素在非隔离透明组内的有效不透明度
// 入参: x 设备X, y 设备Y, alpha 本次绘制的有效不透明度[0,1]
func (g *nonIsolatedGroup) recordAlpha(x, y int, alpha float32) {
	if g == nil || len(g.alpha) == 0 || alpha <= 0 {
		return
	}
	if alpha > 1 {
		alpha = 1
	}
	idx := (y-g.origin.Y)*g.width + (x - g.origin.X)
	cur := g.alpha[idx]
	g.alpha[idx] = cur + alpha - cur*alpha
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

// compileSoftMaskLUT 将SoftMask的可选Transfer传递函数预编译为256级查找表，消除每像素闭包调用
// 入参: maskSpec 软蒙版配置
// 返回: *[256]uint8 预编译查找表（无Transfer时返回nil）
func compileSoftMaskLUT(maskSpec *SoftMask) *[256]uint8 {
	if maskSpec == nil || maskSpec.Transfer == nil {
		return nil
	}
	lut := new([256]uint8)
	for i := range 256 {
		lut[i] = clampByte(float64(clampUnit32(maskSpec.Transfer(float32(i)/255.0))) * 255.0)
	}
	return lut
}

// renderSoftMask 将SoftMask配置的矢量Scene或位图Surface按图层矩阵与Bounds渲染至目标区域（位图蒙版走轴对齐/仿射扫描线特化）
// 入参: b 预算跟踪器, ws 瓦片工作空间, mask 软蒙版配置, mat 图层矩阵, maskRect 目标设备像素矩形
// 返回: *Surface 与maskRect同尺寸的蒙版表面, *tileRGBABuf 若来自复用池则返回缓冲指针, int64 记账内存字节数, error 预算或渲染错误
func renderSoftMask(b *budget, ws *tileWorkspace, mask *SoftMask, mat Matrix, maskRect image.Rectangle) (*Surface, *tileRGBABuf, int64, error) {
	if mask == nil || (mask.Scene == nil && mask.Surface == nil) || maskRect.Empty() {
		return nil, nil, 0, nil
	}
	surf, ownBuf, memBytes, err := allocTileOffscreen(b, ws, maskRect, PixelRGBA8Premul, SRGB())
	if err != nil {
		return nil, nil, 0, err
	}
	totalMat := mat.Mul(normalizeMatrix(mask.Matrix))
	if mask.Scene != nil {
		m := Translate(-float64(maskRect.Min.X), -float64(maskRect.Min.Y)).Mul(totalMat)
		if !mask.Bounds.Empty() {
			if rect, ok := pathRectTransformed(rectPath(mask.Bounds), totalMat); ok {
				clipped := rectToPixelBounds(rect).Intersect(maskRect)
				if clipped.Empty() {
					return surf, ownBuf, memBytes, nil
				}
				localClip := clipped.Sub(maskRect.Min)
				if mask.Backdrop.A > 0 {
					clearSurfaceRegion(surf, localClip, mask.Backdrop)
				}
				if err := Render(b.ctx, mask.Scene, surf, RenderOptions{Transform: m, Region: &localClip, ColorSpace: SRGB(), Workers: 1, Limits: b.limits}); err != nil {
					releaseTileRGBA(ws, ownBuf)
					b.releaseMemory(memBytes)
					return nil, nil, 0, err
				}
				return surf, ownBuf, memBytes, nil
			}
			rec := NewRecorder()
			rec.PushClip(rectPath(mask.Bounds), FillNonZero)
			if mask.Backdrop.A > 0 {
				rec.Fill(rectPath(mask.Bounds), FillNonZero, Solid(mask.Backdrop))
			}
			rec.DrawScene(mask.Scene, Identity(), 1)
			rec.PopClip()
			if err := Render(b.ctx, rec.Finish(), surf, RenderOptions{Transform: m, ColorSpace: SRGB(), Workers: 1, Limits: b.limits}); err != nil {
				releaseTileRGBA(ws, ownBuf)
				b.releaseMemory(memBytes)
				return nil, nil, 0, err
			}
			return surf, ownBuf, memBytes, nil
		}
		if mask.Backdrop.A > 0 {
			surf.Clear(mask.Backdrop)
		}
		if err := Render(b.ctx, mask.Scene, surf, RenderOptions{Transform: m, ColorSpace: SRGB(), Workers: 1, Limits: b.limits}); err != nil {
			releaseTileRGBA(ws, ownBuf)
			b.releaseMemory(memBytes)
			return nil, nil, 0, err
		}
		return surf, ownBuf, memBytes, nil
	}
	if mask.Backdrop.A > 0 {
		surf.Clear(mask.Backdrop)
	}
	src := mask.Surface
	if !src.valid() {
		return surf, ownBuf, memBytes, nil
	}
	bounds := mask.Bounds
	if bounds.Empty() {
		bounds = RectXYWH(0, 0, float64(src.Width), float64(src.Height))
	}
	inv, ok := totalMat.Invert()
	if !ok {
		return surf, ownBuf, memBytes, nil
	}
	if inv.IsAffine() {
		axis0 := math.Abs(inv[1]) <= 1e-12 && math.Abs(inv[3]) <= 1e-12
		axis90 := !axis0 && math.Abs(inv[0]) <= 1e-12 && math.Abs(inv[4]) <= 1e-12
		if axis0 || axis90 {
			cmd := compiledOp{
				op:        opDrawImage,
				surface:   src,
				dstRect:   bounds,
				pxBounds:  maskRect,
				matrix:    totalMat,
				invMatrix: inv,
				hasInv:    true,
				filter:    FilterBilinear,
				opacity:   1,
				blend:     BlendNormal,
			}
			cmd.imgPlan = compileAxisAlignedImagePlan(&cmd, maskRect)
			if cmd.imgPlan != nil {
				ok := drawAxisAlignedImage(&cmd, surf, maskRect.Min, maskRect, maskRect, nil, nil)
				cmd.imgPlan.release()
				cmd.imgPlan = nil
				if ok {
					return surf, ownBuf, memBytes, nil
				}
			}
		}
		sxToPix := float64(src.Width) / bounds.Width()
		syToPix := float64(src.Height) / bounds.Height()
		m0, m1, m2, m3, m4, m5 := inv[0], inv[1], inv[2], inv[3], inv[4], inv[5]
		dux := m0 * sxToPix
		dvx := m3 * syToPix
		srcWf, srcHf := float64(src.Width), float64(src.Height)
		if src.Format == PixelRGBA8Premul && src.Space.IsSRGB() && src.Width > 1 && src.Height > 1 {
			wMax, hMax := src.Width-1, src.Height-1
			sData, sStride := src.Data, src.Stride
			for y := maskRect.Min.Y; y < maskRect.Max.Y; y++ {
				dy := y - maskRect.Min.Y
				dRow := surf.Data[dy*surf.Stride:]
				py := float64(y) + 0.5
				uRow := (m1*py+m2-bounds.Min.X)*sxToPix + 0.5*dux
				vRow := (m4*py+m5-bounds.Min.Y)*syToPix + 0.5*dvx
				for x := maskRect.Min.X; x < maskRect.Max.X; x++ {
					fxIdx := float64(x)
					cu := uRow + fxIdx*dux
					cv := vRow + fxIdx*dvx
					if cu < 0 || cu > srcWf || cv < 0 || cv > srcHf {
						continue
					}
					fx, fy := cu-0.5, cv-0.5
					x0 := int(math.Floor(fx))
					y0 := int(math.Floor(fy))
					tx := float32(fx - float64(x0))
					ty := float32(fy - float64(y0))
					ix0 := min(max(x0, 0), wMax)
					ix1 := min(max(x0+1, 0), wMax)
					iy0 := min(max(y0, 0), hMax)
					iy1 := min(max(y0+1, 0), hMax)
					r0 := sData[iy0*sStride:]
					r1 := sData[iy1*sStride:]
					o0, o1 := ix0*4, ix1*4
					ux, uy := 1-tx, 1-ty
					w00, w10, w01, w11 := ux*uy, tx*uy, ux*ty, tx*ty
					af := float32(r0[o0+3])*w00 + float32(r0[o1+3])*w10 + float32(r1[o0+3])*w01 + float32(r1[o1+3])*w11
					if af < 0.000255 {
						continue
					}
					rf := float32(r0[o0])*w00 + float32(r0[o1])*w10 + float32(r1[o0])*w01 + float32(r1[o1])*w11
					gf := float32(r0[o0+1])*w00 + float32(r0[o1+1])*w10 + float32(r1[o0+1])*w01 + float32(r1[o1+1])*w11
					bf := float32(r0[o0+2])*w00 + float32(r0[o1+2])*w10 + float32(r1[o0+2])*w01 + float32(r1[o1+2])*w11
					r8 := clampByte(float64(rf))
					g8 := clampByte(float64(gf))
					b8 := clampByte(float64(bf))
					a8 := clampByte(float64(af))
					do := (x - maskRect.Min.X) * 4
					if a8 == 255 {
						binary.LittleEndian.PutUint32(dRow[do:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|0xFF000000)
					} else {
						blendPremulPixel32SWAR(dRow[do:], uint32(r8)|uint32(g8)<<8|uint32(b8)<<16|uint32(a8)<<24)
					}
				}
			}
			return surf, ownBuf, memBytes, nil
		}
		if (src.Format == PixelAlpha8 || src.Format == PixelGray8) && src.Width > 1 && src.Height > 1 {
			wMax, hMax := src.Width-1, src.Height-1
			sData, sStride := src.Data, src.Stride
			isAlpha := src.Format == PixelAlpha8
			for y := maskRect.Min.Y; y < maskRect.Max.Y; y++ {
				dy := y - maskRect.Min.Y
				dRow := surf.Data[dy*surf.Stride:]
				py := float64(y) + 0.5
				uRow := (m1*py+m2-bounds.Min.X)*sxToPix + 0.5*dux
				vRow := (m4*py+m5-bounds.Min.Y)*syToPix + 0.5*dvx
				for x := maskRect.Min.X; x < maskRect.Max.X; x++ {
					fxIdx := float64(x)
					cu := uRow + fxIdx*dux
					cv := vRow + fxIdx*dvx
					if cu < 0 || cu > srcWf || cv < 0 || cv > srcHf {
						continue
					}
					fx, fy := cu-0.5, cv-0.5
					x0 := int(math.Floor(fx))
					y0 := int(math.Floor(fy))
					tx := float32(fx - float64(x0))
					ty := float32(fy - float64(y0))
					ix0 := min(max(x0, 0), wMax)
					ix1 := min(max(x0+1, 0), wMax)
					iy0 := min(max(y0, 0), hMax)
					iy1 := min(max(y0+1, 0), hMax)
					r0 := sData[iy0*sStride:]
					r1 := sData[iy1*sStride:]
					ux, uy := 1-tx, 1-ty
					vf := float32(r0[ix0])*(ux*uy) + float32(r0[ix1])*(tx*uy) + float32(r1[ix0])*(ux*ty) + float32(r1[ix1])*(tx*ty)
					v8 := clampByte(float64(vf))
					do := (x - maskRect.Min.X) * 4
					if isAlpha {
						if v8 == 0 {
							continue
						}
						v32 := uint32(v8)
						blendPremulPixel32SWAR(dRow[do:], v32|v32<<8|v32<<16|v32<<24)
					} else {
						v32 := uint32(v8)
						binary.LittleEndian.PutUint32(dRow[do:], v32|v32<<8|v32<<16|0xFF000000)
					}
				}
			}
			return surf, ownBuf, memBytes, nil
		}
		for y := maskRect.Min.Y; y < maskRect.Max.Y; y++ {
			dy := y - maskRect.Min.Y
			py := float64(y) + 0.5
			uRow := (m1*py+m2-bounds.Min.X)*sxToPix + 0.5*dux
			vRow := (m4*py+m5-bounds.Min.Y)*syToPix + 0.5*dvx
			for x := maskRect.Min.X; x < maskRect.Max.X; x++ {
				fxIdx := float64(x)
				cu := uRow + fxIdx*dux
				cv := vRow + fxIdx*dvx
				if cu < 0 || cu > srcWf || cv < 0 || cv > srcHf {
					continue
				}
				pm := sampleSurfacePremul(src, cu, cv, FilterBilinear, SpreadPad, 1, 1)
				if pm.A <= 1e-6 {
					continue
				}
				writeBlendedPremulPixelInSpace(surf, x-maskRect.Min.X, dy, pm, src.Space, 255, BlendNormal)
			}
		}
		return surf, ownBuf, memBytes, nil
	}
	sxToPix := float64(src.Width) / bounds.Width()
	syToPix := float64(src.Height) / bounds.Height()
	for y := maskRect.Min.Y; y < maskRect.Max.Y; y++ {
		dy := y - maskRect.Min.Y
		for x := maskRect.Min.X; x < maskRect.Max.X; x++ {
			lp := inv.TransformPoint(Point{X: float64(x) + 0.5, Y: float64(y) + 0.5})
			if lp.X < bounds.Min.X || lp.X > bounds.Max.X || lp.Y < bounds.Min.Y || lp.Y > bounds.Max.Y {
				continue
			}
			u := (lp.X - bounds.Min.X) * sxToPix
			v := (lp.Y - bounds.Min.Y) * syToPix
			pm := sampleSurfacePremul(src, u, v, FilterBilinear, SpreadPad, 1, 1)
			if pm.A <= 1e-6 {
				continue
			}
			writeBlendedPremulPixelInSpace(surf, x-maskRect.Min.X, dy, pm, src.Space, 255, BlendNormal)
		}
	}
	return surf, ownBuf, memBytes, nil
}

// applyBackdropFilter 截取父表面背景区域执行背景滤镜并按图层裁剪与蒙版写回父表面
// 入参: b 预算跟踪器, filter 背景滤镜, dst 父表面, dstOrigin 父表面原点, offRect 背景区域, tileRect 瓦片矩形, clipRect 裁剪区域, softMask 可选软蒙版表面, maskOrigin 软蒙版原点, maskSpec 可选软蒙版参数, maskLUT 可选传递查找表, clipMask 可选裁剪掩码
// 返回: error 内存限额或滤镜错误
func applyBackdropFilter(b *budget, filter Filter, dst *Surface, dstOrigin image.Point, offRect, tileRect, clipRect image.Rectangle, softMask *Surface, maskOrigin image.Point, maskSpec *SoftMask, maskLUT *[256]uint8, clipMask []byte) error {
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
	compositeOffscreen(filtered, offRect.Min, dst, dstOrigin, tileRect, clipRect, 1, BlendSrc, softMask, maskOrigin, maskSpec, maskLUT, clipMask)
	return nil
}

// compositeOffscreen 将瓦片离屏图层表面按透明度、软蒙版、裁剪掩码与混合模式合入父表面
// 入参: src 离屏表面, srcOrigin 离屏表面原点, dst 父表面, dstOrigin 父表面原点, tileRect 瓦片矩形, clipRect 有效裁剪区域, opacity 图层透明度, mode 混合模式, softMask 可选软蒙版表面, maskOrigin 软蒙版原点, maskSpec 可选软蒙版参数, maskLUT 可选传递查找表, clipMask 可选裁剪掩码
func compositeOffscreen(src *Surface, srcOrigin image.Point, dst *Surface, dstOrigin image.Point, tileRect, clipRect image.Rectangle, opacity float32, mode BlendMode, softMask *Surface, maskOrigin image.Point, maskSpec *SoftMask, maskLUT *[256]uint8, clipMask []byte) {
	if opacity <= 0 {
		return
	}
	tw := tileRect.Dx()
	if src.Format == PixelRGBA8Premul && dst.Format == PixelRGBA8Premul && src.Space.IsSRGB() && dst.Space.IsSRGB() && mode == BlendNormal {
		opByte := uint32(clampByte(float64(opacity) * 255.0))
		if opByte == 0 {
			return
		}
		if softMask != nil && maskSpec != nil && softMask.Format == PixelRGBA8Premul {
			maskMode := maskSpec.Mode
			for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
				sRow := src.Data[(y-srcOrigin.Y)*src.Stride:]
				dRow := dst.Data[(y-dstOrigin.Y)*dst.Stride:]
				smRow := softMask.Data[(y-maskOrigin.Y)*softMask.Stride:]
				mRow := (y - tileRect.Min.Y) * tw
				for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
					s := binary.LittleEndian.Uint32(sRow[(x-srcOrigin.X)*4:])
					if s>>24 == 0 {
						continue
					}
					smo := (x - maskOrigin.X) * 4
					var mv uint32
					switch maskMode {
					case MaskLuminosity:
						mv = (13933*uint32(smRow[smo]) + 46871*uint32(smRow[smo+1]) + 4732*uint32(smRow[smo+2]) + 32768) >> 16
					case MaskLuminosityBT601:
						mv = (19595*uint32(smRow[smo]) + 38470*uint32(smRow[smo+1]) + 7471*uint32(smRow[smo+2]) + 32768) >> 16
					default:
						mv = uint32(smRow[smo+3])
					}
					if maskLUT != nil {
						mv = uint32(maskLUT[mv])
					}
					if mv == 0 {
						continue
					}
					scale := mv
					if opByte < 255 {
						scale = div255(scale * opByte)
						if scale == 0 {
							continue
						}
					}
					if clipMask != nil {
						cov := uint32(clipMask[mRow+(x-tileRect.Min.X)])
						if cov == 0 {
							continue
						}
						if cov < 255 {
							scale = div255(scale * cov)
							if scale == 0 {
								continue
							}
						}
					}
					blendPackedPremulRGBA8(dRow[(x-dstOrigin.X)*4:], s, scale)
				}
			}
			return
		}
		if softMask == nil {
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
	}
	if src.Format == PixelRGBA8Premul && dst.Format == PixelRGBA8Premul && src.Space.IsSRGB() && dst.Space.IsSRGB() {
		opByte := uint32(clampByte(float64(opacity) * 255.0))
		if opByte == 0 && blendPreservesZeroSrc(mode) {
			return
		}
		if softMask == nil && clipMask == nil {
			count := clipRect.Dx()
			if count <= 0 {
				return
			}
			srcXOff := (clipRect.Min.X - srcOrigin.X) * 4
			dstXOff := (clipRect.Min.X - dstOrigin.X) * 4
			for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
				sPix := src.Data[(y-srcOrigin.Y)*src.Stride+srcXOff:]
				dPix := dst.Data[(y-dstOrigin.Y)*dst.Stride+dstXOff:]
				blendRowRGBA8Mode(dPix, sPix, count, opByte, mode)
			}
			return
		}
		hasSoft := softMask != nil && maskSpec != nil && softMask.Format == PixelRGBA8Premul
		if softMask == nil || hasSoft {
			skipZero := blendPreservesZeroSrc(mode)
			for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
				sRow := src.Data[(y-srcOrigin.Y)*src.Stride:]
				dRow := dst.Data[(y-dstOrigin.Y)*dst.Stride:]
				var smRow []byte
				if hasSoft {
					smRow = softMask.Data[(y-maskOrigin.Y)*softMask.Stride:]
				}
				mRow := (y - tileRect.Min.Y) * tw
				for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
					cov := uint32(255)
					if clipMask != nil {
						cov = uint32(clipMask[mRow+(x-tileRect.Min.X)])
						if cov == 0 {
							continue
						}
					}
					so := (x - srcOrigin.X) * 4
					sa := sRow[so+3]
					if skipZero && sa == 0 {
						continue
					}
					scale := opByte
					if hasSoft {
						smo := (x - maskOrigin.X) * 4
						var mv uint32
						switch maskSpec.Mode {
						case MaskLuminosity:
							mv = (13933*uint32(smRow[smo]) + 46871*uint32(smRow[smo+1]) + 4732*uint32(smRow[smo+2]) + 32768) >> 16
						case MaskLuminosityBT601:
							mv = (19595*uint32(smRow[smo]) + 38470*uint32(smRow[smo+1]) + 7471*uint32(smRow[smo+2]) + 32768) >> 16
						default:
							mv = uint32(smRow[smo+3])
						}
						if maskLUT != nil {
							mv = uint32(maskLUT[mv])
						}
						if mv < 255 {
							scale = div255(scale * mv)
						}
					}
					if cov < 255 {
						scale = div255(scale * cov)
					}
					if scale == 0 {
						if skipZero {
							continue
						}
						blendPixelRGBA8(dRow[(x-dstOrigin.X)*4:], 0, 0, 0, 0, uint8(cov), mode)
						continue
					}
					blendPixelRGBA8(dRow[(x-dstOrigin.X)*4:], sRow[so], sRow[so+1], sRow[so+2], sa, uint8(scale), mode)
				}
			}
			return
		}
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
			factor := opacity * sampleSoftMaskFactor(softMask, maskOrigin, maskSpec, maskLUT, x, y)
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
			dst.setPixelPremulRaw(x, y, src.PixelPremulAt(rect.Min.X+x-srcOrigin.X, sy))
		}
	}
}

// sampleSoftMaskFactor 计算单个设备像素处的软蒙版调制系数
// 入参: softMask 软蒙版表面, maskOrigin 软蒙版设备原点, maskSpec 软蒙版配置, maskLUT 可选传递查找表, x 设备X, y 设备Y
// 返回: float32 调制因子[0,1]
func sampleSoftMaskFactor(softMask *Surface, maskOrigin image.Point, maskSpec *SoftMask, maskLUT *[256]uint8, x, y int) float32 {
	if softMask == nil || maskSpec == nil {
		return 1
	}
	mp := softMask.PixelPremulAt(x-maskOrigin.X, y-maskOrigin.Y)
	var mv float32
	switch maskSpec.Mode {
	case MaskLuminosity:
		mv = 0.2126*mp.R + 0.7152*mp.G + 0.0722*mp.B
	case MaskLuminosityBT601:
		mv = 0.299*mp.R + 0.587*mp.G + 0.114*mp.B
	default:
		mv = mp.A
	}
	if maskLUT != nil {
		return float32(maskLUT[clampByte(float64(mv)*255.0)]) / 255.0
	}
	return clampUnit32(mv)
}

// compositeNonIsolatedGroup 将非隔离非挖空透明组按ISO 32000-1/W3C背景移除语义合回父表面
// 入参: src 组离屏结果表面, offRect 离屏区域, ng 非隔离组状态, dst 父表面, dstOrigin 父表面原点, tileRect 瓦片矩形, clipRect 裁剪区域, opacity 组透明度, mode 组混合模式, softMask 可选软蒙版, maskOrigin 软蒙版原点, maskSpec 软蒙版配置, maskLUT 可选传递查找表, clipMask 裁剪掩码
func compositeNonIsolatedGroup(src *Surface, offRect image.Rectangle, ng *nonIsolatedGroup, dst *Surface, dstOrigin image.Point, tileRect, clipRect image.Rectangle, opacity float32, mode BlendMode, softMask *Surface, maskOrigin image.Point, maskSpec *SoftMask, maskLUT *[256]uint8, clipMask []byte) {
	if opacity <= 0 || ng == nil || ng.backdrop == nil {
		return
	}
	tw := tileRect.Dx()
	ow := offRect.Dx()
	if mode == BlendNormal && src.Format == PixelRGBA8Premul && dst.Format == PixelRGBA8Premul && ng.backdrop.Format == PixelRGBA8Premul && src.Space.IsSRGB() && dst.Space.IsSRGB() {
		opByte := uint32(clampByte(float64(opacity) * 255.0))
		if opByte == 0 {
			return
		}
		if opByte == 255 && softMask == nil && clipMask == nil {
			bytesLen := clipRect.Dx() * 4
			if bytesLen <= 0 {
				return
			}
			sxOff := (clipRect.Min.X - offRect.Min.X) * 4
			dxOff := (clipRect.Min.X - dstOrigin.X) * 4
			for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
				so := (y-offRect.Min.Y)*src.Stride + sxOff
				do := (y-dstOrigin.Y)*dst.Stride + dxOff
				copy(dst.Data[do:do+bytesLen], src.Data[so:so+bytesLen])
			}
			return
		}
		hasSoft := softMask != nil && maskSpec != nil && softMask.Format == PixelRGBA8Premul
		for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
			sy := y - offRect.Min.Y
			dy := y - dstOrigin.Y
			sRow := src.Data[sy*src.Stride:]
			bRow := ng.backdrop.Data[sy*ng.backdrop.Stride:]
			dRow := dst.Data[dy*dst.Stride:]
			var smRow []byte
			if hasSoft {
				smRow = softMask.Data[(y-maskOrigin.Y)*softMask.Stride:]
			}
			mRow := (y - tileRect.Min.Y) * tw
			for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
				m := opByte
				if clipMask != nil {
					cov := uint32(clipMask[mRow+(x-tileRect.Min.X)])
					if cov == 0 {
						continue
					}
					if cov < 255 {
						m = div255(m * cov)
						if m == 0 {
							continue
						}
					}
				}
				if hasSoft {
					smo := (x - maskOrigin.X) * 4
					var mv uint32
					switch maskSpec.Mode {
					case MaskLuminosity:
						mv = (13933*uint32(smRow[smo]) + 46871*uint32(smRow[smo+1]) + 4732*uint32(smRow[smo+2]) + 32768) >> 16
					case MaskLuminosityBT601:
						mv = (19595*uint32(smRow[smo]) + 38470*uint32(smRow[smo+1]) + 7471*uint32(smRow[smo+2]) + 32768) >> 16
					default:
						mv = uint32(smRow[smo+3])
					}
					if maskLUT != nil {
						mv = uint32(maskLUT[mv])
					}
					if mv == 0 {
						continue
					}
					if mv < 255 {
						m = div255(m * mv)
						if m == 0 {
							continue
						}
					}
				}
				so := (x - offRect.Min.X) * 4
				do := (x - dstOrigin.X) * 4
				if m == 255 {
					dRow[do], dRow[do+1], dRow[do+2], dRow[do+3] = sRow[so], sRow[so+1], sRow[so+2], sRow[so+3]
					continue
				}
				inv := 255 - m
				dRow[do] = uint8(div255(uint32(bRow[so])*inv + uint32(sRow[so])*m))
				dRow[do+1] = uint8(div255(uint32(bRow[so+1])*inv + uint32(sRow[so+1])*m))
				dRow[do+2] = uint8(div255(uint32(bRow[so+2])*inv + uint32(sRow[so+2])*m))
				dRow[do+3] = uint8(div255(uint32(bRow[so+3])*inv + uint32(sRow[so+3])*m))
			}
		}
		return
	}
	const inv255 = float32(1.0 / 255.0)
	for y := clipRect.Min.Y; y < clipRect.Max.Y; y++ {
		sy := y - offRect.Min.Y
		dy := y - dstOrigin.Y
		mRow := (y - tileRect.Min.Y) * tw
		for x := clipRect.Min.X; x < clipRect.Max.X; x++ {
			sx := x - offRect.Min.X
			cov := uint8(255)
			if clipMask != nil {
				cov = clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
			}
			maskFactor := sampleSoftMaskFactor(softMask, maskOrigin, maskSpec, maskLUT, x, y)
			m := opacity * maskFactor * float32(cov) * inv255
			if m <= 0 {
				continue
			}
			cn := src.PixelPremulAt(sx, sy)
			b0 := ng.backdrop.PixelPremulAt(sx, sy)
			dx := x - dstOrigin.X
			if mode == BlendNormal {
				if m >= 1-1e-6 {
					dst.setPixelPremulRaw(dx, dy, cn)
					continue
				}
				inv := 1 - m
				dst.setPixelPremulRaw(dx, dy, Color{
					R: b0.R*inv + cn.R*m,
					G: b0.G*inv + cn.G*m,
					B: b0.B*inv + cn.B*m,
					A: b0.A*inv + cn.A*m,
				})
				continue
			}
			ag := float32(0)
			if len(ng.alpha) > 0 {
				ag = ng.alpha[sy*ow+sx]
			}
			if ag <= 1e-6 {
				continue
			}
			invAg := 1 - ag
			net := Color{
				R: clampUnit32(cn.R-b0.R*invAg) * m,
				G: clampUnit32(cn.G-b0.G*invAg) * m,
				B: clampUnit32(cn.B-b0.B*invAg) * m,
				A: clampUnit32(ag * m),
			}
			writeBlendedPremulPixelInSpace(dst, dx, dy, net, src.Space, 255, mode)
		}
	}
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
	target.setPixelPremulRaw(dstX, dstY, Color{
		R: prev.R*inv + r.R*shape,
		G: prev.G*inv + r.G*shape,
		B: prev.B*inv + r.B*shape,
		A: prev.A*inv + r.A*shape,
	})
	idx := dstY*ks.width + dstX
	ks.shape[idx] = ks.shape[idx] + shape - ks.shape[idx]*shape
}

// compositeIntoKnockout 将挖空组内的直接子图层按其形状覆盖率与透明度挖空合入父挖空组
// 入参: src 子图层离屏表面, offRect 子图层区域, childShape 子图层累计形状, childBackdrop 子图层若非隔离时的初始背景, parentKS 父挖空组状态, dst 父挖空组表面, tileRect 瓦片矩形, clipRect 有效裁剪区, opacity 子图层透明度, mode 混合模式, softMask 可选软蒙版, maskOrigin 软蒙版原点, maskSpec 软蒙版配置, maskLUT 可选传递查找表, clipMask 裁剪掩码
func compositeIntoKnockout(src *Surface, offRect image.Rectangle, childShape []float32, childBackdrop *Surface, parentKS *knockoutState, dst *Surface, tileRect, clipRect image.Rectangle, opacity float32, mode BlendMode, softMask *Surface, maskOrigin image.Point, maskSpec *SoftMask, maskLUT *[256]uint8, clipMask []byte) {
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
			maskFactor := sampleSoftMaskFactor(softMask, maskOrigin, maskSpec, maskLUT, x, y)
			effShape := rawShape * clipFactor
			if effShape <= 1e-6 {
				continue
			}
			pm := src.PixelPremulAt(sx, sy)
			if childBackdrop != nil {
				b0 := childBackdrop.PixelPremulAt(sx, sy)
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
// 入参: src 挖空组结果表面, offRect 离屏区域, ks 挖空组状态, dst 父表面, dstOrigin 父表面原点, tileRect 瓦片矩形, clipRect 裁剪区域, opacity 组透明度, mode 组混合模式, softMask 可选软蒙版, maskOrigin 软蒙版原点, maskSpec 软蒙版配置, maskLUT 可选传递查找表, clipMask 裁剪掩码
func compositeNonIsolatedKnockout(src *Surface, offRect image.Rectangle, ks *knockoutState, dst *Surface, dstOrigin image.Point, tileRect, clipRect image.Rectangle, opacity float32, mode BlendMode, softMask *Surface, maskOrigin image.Point, maskSpec *SoftMask, maskLUT *[256]uint8, clipMask []byte) {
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
			maskFactor := sampleSoftMaskFactor(softMask, maskOrigin, maskSpec, maskLUT, x, y)
			m := opacity * maskFactor * float32(cov) * inv255
			if m <= 0 {
				continue
			}
			cg := src.PixelPremulAt(sx, sy)
			b0 := ks.backdrop.PixelPremulAt(sx, sy)
			dx := x - dstOrigin.X
			if mode == BlendNormal {
				if m >= 1-1e-6 {
					dst.setPixelPremulRaw(dx, dy, cg)
					continue
				}
				inv := 1 - m
				dst.setPixelPremulRaw(dx, dy, Color{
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
// 入参: parent 父形状跟踪器, childShape 子图层形状数组, offRect 子图层区域, tileRect 瓦片矩形, clipRect 裁剪区域, softMask 可选软蒙版, maskOrigin 软蒙版原点, maskSpec 软蒙版配置, maskLUT 可选传递查找表, clipMask 裁剪掩码
func mergeChildShape(parent *shapeTracker, childShape []float32, offRect, tileRect, clipRect image.Rectangle, softMask *Surface, maskOrigin image.Point, maskSpec *SoftMask, maskLUT *[256]uint8, clipMask []byte) {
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
				f *= sampleSoftMaskFactor(softMask, maskOrigin, maskSpec, maskLUT, x, y)
			}
			parent.record(x, y, f)
		}
	}
}

// mergeNonIsolatedAlpha 将弹出子图层的有效alpha贡献累加到父级非隔离透明组
// 入参: parent 父非隔离组, src 子图层表面, childAlpha 子图层若同为非隔离组时的alpha表, offRect 子图层区域, tileRect 瓦片矩形, clipRect 裁剪区域, opacity 子图层透明度, softMask 可选软蒙版, maskOrigin 软蒙版原点, maskSpec 软蒙版配置, maskLUT 可选传递查找表, clipMask 裁剪掩码
func mergeNonIsolatedAlpha(parent *nonIsolatedGroup, src *Surface, childAlpha []float32, offRect, tileRect, clipRect image.Rectangle, opacity float32, softMask *Surface, maskOrigin image.Point, maskSpec *SoftMask, maskLUT *[256]uint8, clipMask []byte) {
	if parent == nil || len(parent.alpha) == 0 || opacity <= 0 {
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
			var a float32
			if len(childAlpha) > 0 {
				a = childAlpha[sy*ow+sx]
			} else {
				a = src.PixelPremulAt(sx, sy).A
			}
			a *= opacity
			if a <= 0 {
				continue
			}
			if clipMask != nil {
				cov := clipMask[mRow+(x-tileRect.Min.X)]
				if cov == 0 {
					continue
				}
				a *= float32(cov) * inv255
			}
			if softMask != nil && maskSpec != nil {
				a *= sampleSoftMaskFactor(softMask, maskOrigin, maskSpec, maskLUT, x, y)
			}
			parent.recordAlpha(x, y, a)
		}
	}
}
