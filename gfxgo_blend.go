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

import "math"

// BlendMode 定义W3C Compositing Level 2颜色混合及Porter-Duff合成模式
type BlendMode uint8

// 混合与合成模式枚举
const (
	BlendNormal BlendMode = iota
	BlendMultiply
	BlendScreen
	BlendOverlay
	BlendDarken
	BlendLighten
	BlendColorDodge
	BlendColorBurn
	BlendHardLight
	BlendSoftLight
	BlendDifference
	BlendExclusion
	BlendHue
	BlendSaturation
	BlendColor
	BlendLuminosity
	BlendClear
	BlendSrc
	BlendDst
	BlendDstOver
	BlendSrcIn
	BlendDstIn
	BlendSrcOut
	BlendDstOut
	BlendSrcAtop
	BlendDstAtop
	BlendXor
	BlendPlus
)

// BlendPremul 对两个预乘浮点像素执行16种颜色混合或12种Porter-Duff合成
// 入参: src 源预乘颜色, dst 目标预乘颜色, mode 混合模式
// 返回: Color 合成后的预乘颜色
func BlendPremul(src, dst Color, mode BlendMode) Color {
	if mode == BlendNormal {
		inv := 1 - src.A
		return Color{
			R: src.R + dst.R*inv,
			G: src.G + dst.G*inv,
			B: src.B + dst.B*inv,
			A: src.A + dst.A*inv,
		}
	}
	switch mode {
	case BlendClear:
		return Transparent
	case BlendSrc:
		return src
	case BlendDst:
		return dst
	case BlendDstOver:
		inv := 1 - dst.A
		return Color{R: dst.R + src.R*inv, G: dst.G + src.G*inv, B: dst.B + src.B*inv, A: dst.A + src.A*inv}
	case BlendSrcIn:
		return Color{R: src.R * dst.A, G: src.G * dst.A, B: src.B * dst.A, A: src.A * dst.A}
	case BlendDstIn:
		return Color{R: dst.R * src.A, G: dst.G * src.A, B: dst.B * src.A, A: dst.A * src.A}
	case BlendSrcOut:
		inv := 1 - dst.A
		return Color{R: src.R * inv, G: src.G * inv, B: src.B * inv, A: src.A * inv}
	case BlendDstOut:
		inv := 1 - src.A
		return Color{R: dst.R * inv, G: dst.G * inv, B: dst.B * inv, A: dst.A * inv}
	case BlendSrcAtop:
		inv := 1 - src.A
		return Color{R: src.R*dst.A + dst.R*inv, G: src.G*dst.A + dst.G*inv, B: src.B*dst.A + dst.B*inv, A: dst.A}
	case BlendDstAtop:
		inv := 1 - dst.A
		return Color{R: dst.R*src.A + src.R*inv, G: dst.G*src.A + src.G*inv, B: dst.B*src.A + src.B*inv, A: src.A}
	case BlendXor:
		invS, invD := 1-src.A, 1-dst.A
		return Color{R: src.R*invD + dst.R*invS, G: src.G*invD + dst.G*invS, B: src.B*invD + dst.B*invS, A: src.A*invD + dst.A*invS}
	case BlendPlus:
		return Color{R: clampUnit32(src.R + dst.R), G: clampUnit32(src.G + dst.G), B: clampUnit32(src.B + dst.B), A: clampUnit32(src.A + dst.A)}
	}
	if src.A <= 0 {
		return dst
	}
	if dst.A <= 0 {
		return src
	}
	sr, sg, sb := src.R/src.A, src.G/src.A, src.B/src.A
	dr, dg, db := dst.R/dst.A, dst.G/dst.A, dst.B/dst.A
	var br, bg, bb float32
	switch mode {
	case BlendMultiply:
		br, bg, bb = sr*dr, sg*dg, sb*db
	case BlendScreen:
		br, bg, bb = sr+dr-sr*dr, sg+dg-sg*dg, sb+db-sb*db
	case BlendOverlay:
		br, bg, bb = hardLightChan(dr, sr), hardLightChan(dg, sg), hardLightChan(db, sb)
	case BlendDarken:
		br, bg, bb = min(sr, dr), min(sg, dg), min(sb, db)
	case BlendLighten:
		br, bg, bb = max(sr, dr), max(sg, dg), max(sb, db)
	case BlendColorDodge:
		br, bg, bb = colorDodgeChan(dr, sr), colorDodgeChan(dg, sg), colorDodgeChan(db, sb)
	case BlendColorBurn:
		br, bg, bb = colorBurnChan(dr, sr), colorBurnChan(dg, sg), colorBurnChan(db, sb)
	case BlendHardLight:
		br, bg, bb = hardLightChan(sr, dr), hardLightChan(sg, dg), hardLightChan(sb, db)
	case BlendSoftLight:
		br, bg, bb = softLightChan(dr, sr), softLightChan(dg, sg), softLightChan(db, sb)
	case BlendDifference:
		br, bg, bb = abs32(dr-sr), abs32(dg-sg), abs32(db-sb)
	case BlendExclusion:
		br, bg, bb = dr+sr-2*dr*sr, dg+sg-2*dg*sg, db+sb-2*db*sb
	case BlendHue:
		hr, hg, hb := setSat(sr, sg, sb, sat(dr, dg, db))
		br, bg, bb = setLum(hr, hg, hb, lum(dr, dg, db))
	case BlendSaturation:
		hr, hg, hb := setSat(dr, dg, db, sat(sr, sg, sb))
		br, bg, bb = setLum(hr, hg, hb, lum(dr, dg, db))
	case BlendColor:
		br, bg, bb = setLum(sr, sg, sb, lum(dr, dg, db))
	case BlendLuminosity:
		br, bg, bb = setLum(dr, dg, db, lum(sr, sg, sb))
	default:
		br, bg, bb = sr, sg, sb
	}
	sa, da := src.A, dst.A
	sd := sa * da
	invS, invD := 1-sa, 1-da
	return Color{
		R: src.R*invD + dst.R*invS + sd*br,
		G: src.G*invD + dst.G*invS + sd*bg,
		B: src.B*invD + dst.B*invS + sd*bb,
		A: sa + da - sd,
	}
}

// blendSolidSpanRGBA8 对连续RGBA8像素段执行纯色SrcOver极速定点数合成（满覆盖与不透明特化）
// 入参: dst 目标行字节切片, sr 预乘红, sg 预乘绿, sb 预乘蓝, sa 透明度, cov 覆盖率[0..255], count 像素数
func blendSolidSpanRGBA8(dst []byte, sr, sg, sb, sa, cov uint8, count int) {
	if count <= 0 || sa == 0 || cov == 0 {
		return
	}
	if cov == 255 && sa == 255 {
		n := count * 4
		_ = dst[n-1]
		for i := 0; i < n; i += 4 {
			dst[i] = sr
			dst[i+1] = sg
			dst[i+2] = sb
			dst[i+3] = 255
		}
		return
	}
	var cr, cg, cb, ca uint32
	if cov == 255 {
		cr, cg, cb, ca = uint32(sr), uint32(sg), uint32(sb), uint32(sa)
	} else {
		c := uint32(cov)
		cr = (uint32(sr)*c + 127) / 255
		cg = (uint32(sg)*c + 127) / 255
		cb = (uint32(sb)*c + 127) / 255
		ca = (uint32(sa)*c + 127) / 255
	}
	if ca == 0 {
		return
	}
	inv := 255 - ca
	n := count * 4
	_ = dst[n-1]
	for i := 0; i < n; i += 4 {
		dst[i] = uint8(cr + (uint32(dst[i])*inv+127)/255)
		dst[i+1] = uint8(cg + (uint32(dst[i+1])*inv+127)/255)
		dst[i+2] = uint8(cb + (uint32(dst[i+2])*inv+127)/255)
		dst[i+3] = uint8(ca + (uint32(dst[i+3])*inv+127)/255)
	}
}

// blendPixelRGBA8 将单个预乘RGBA8像素按覆盖率与混合模式合成到目标位置
// 入参: dst 目标四字节起始切片, sr 源预乘红, sg 源预乘绿, sb 源预乘蓝, sa 源透明度, cov 覆盖率, mode 混合模式
func blendPixelRGBA8(dst []byte, sr, sg, sb, sa, cov uint8, mode BlendMode) {
	if cov == 0 {
		return
	}
	if mode == BlendNormal {
		if sa == 0 {
			return
		}
		if cov == 255 && sa == 255 {
			dst[0], dst[1], dst[2], dst[3] = sr, sg, sb, 255
			return
		}
		var cr, cg, cb, ca uint32
		if cov == 255 {
			cr, cg, cb, ca = uint32(sr), uint32(sg), uint32(sb), uint32(sa)
		} else {
			c := uint32(cov)
			cr = (uint32(sr)*c + 127) / 255
			cg = (uint32(sg)*c + 127) / 255
			cb = (uint32(sb)*c + 127) / 255
			ca = (uint32(sa)*c + 127) / 255
		}
		inv := 255 - ca
		dst[0] = uint8(cr + (uint32(dst[0])*inv+127)/255)
		dst[1] = uint8(cg + (uint32(dst[1])*inv+127)/255)
		dst[2] = uint8(cb + (uint32(dst[2])*inv+127)/255)
		dst[3] = uint8(ca + (uint32(dst[3])*inv+127)/255)
		return
	}
	c := float32(cov) / 255.0
	src := Color{R: float32(sr) / 255.0 * c, G: float32(sg) / 255.0 * c, B: float32(sb) / 255.0 * c, A: float32(sa) / 255.0 * c}
	d := Color{R: float32(dst[0]) / 255.0, G: float32(dst[1]) / 255.0, B: float32(dst[2]) / 255.0, A: float32(dst[3]) / 255.0}
	out := BlendPremul(src, d, mode)
	dst[0] = clampByte(float64(out.R) * 255.0)
	dst[1] = clampByte(float64(out.G) * 255.0)
	dst[2] = clampByte(float64(out.B) * 255.0)
	dst[3] = clampByte(float64(out.A) * 255.0)
}

// hardLightChan 计算单通道强光混合结果
// 入参: s 源通道, d 目标通道
// 返回: float32 混合结果
func hardLightChan(s, d float32) float32 {
	if s <= 0.5 {
		return 2 * s * d
	}
	return 1 - 2*(1-s)*(1-d)
}

// colorDodgeChan 计算单通道颜色减淡混合结果
// 入参: d 背景通道, s 源通道
// 返回: float32 混合结果
func colorDodgeChan(d, s float32) float32 {
	if d <= 0 {
		return 0
	}
	if s >= 1 {
		return 1
	}
	return min(1, d/(1-s))
}

// colorBurnChan 计算单通道颜色加深混合结果
// 入参: d 背景通道, s 源通道
// 返回: float32 混合结果
func colorBurnChan(d, s float32) float32 {
	if d >= 1 {
		return 1
	}
	if s <= 0 {
		return 0
	}
	return 1 - min(1, (1-d)/s)
}

// softLightChan 按W3C Compositing Level 2规范计算单通道柔光混合结果
// 入参: d 背景通道, s 源通道
// 返回: float32 混合结果
func softLightChan(d, s float32) float32 {
	if s <= 0.5 {
		return d - (1-2*s)*d*(1-d)
	}
	var g float32
	if d <= 0.25 {
		g = ((16*d-12)*d + 4) * d
	} else {
		g = float32(math.Sqrt(float64(d)))
	}
	return d + (2*s-1)*(g-d)
}

// lum 返回标准非分离混合亮度分量
// 入参: r 红, g 绿, b 蓝
// 返回: float32 亮度
func lum(r, g, b float32) float32 {
	return 0.3*r + 0.59*g + 0.11*b
}

// sat 返回RGB饱和度跨度
// 入参: r 红, g 绿, b 蓝
// 返回: float32 饱和度
func sat(r, g, b float32) float32 {
	return max(r, max(g, b)) - min(r, min(g, b))
}

// clipColor 按亮度轴将超界RGB分量裁回[0,1]
// 入参: r 红, g 绿, b 蓝
// 返回: float32 红, float32 绿, float32 蓝
func clipColor(r, g, b float32) (float32, float32, float32) {
	l := lum(r, g, b)
	n := min(r, min(g, b))
	x := max(r, max(g, b))
	if n < 0 && l-n > 1e-6 {
		k := l / (l - n)
		r, g, b = l+(r-l)*k, l+(g-l)*k, l+(b-l)*k
	}
	if x > 1 && x-l > 1e-6 {
		k := (1 - l) / (x - l)
		r, g, b = l+(r-l)*k, l+(g-l)*k, l+(b-l)*k
	}
	return r, g, b
}

// setLum 替换RGB颜色亮度并保持色相与饱和度
// 入参: r 红, g 绿, b 蓝, l 目标亮度
// 返回: float32 红, float32 绿, float32 蓝
func setLum(r, g, b, l float32) (float32, float32, float32) {
	d := l - lum(r, g, b)
	return clipColor(r+d, g+d, b+d)
}

// setSat 替换RGB颜色饱和度跨度
// 入参: r 红, g 绿, b 蓝, s 目标饱和度
// 返回: float32 红, float32 绿, float32 蓝
func setSat(r, g, b, s float32) (float32, float32, float32) {
	c := [3]float32{r, g, b}
	idx := [3]int{0, 1, 2}
	if c[idx[0]] > c[idx[1]] {
		idx[0], idx[1] = idx[1], idx[0]
	}
	if c[idx[1]] > c[idx[2]] {
		idx[1], idx[2] = idx[2], idx[1]
	}
	if c[idx[0]] > c[idx[1]] {
		idx[0], idx[1] = idx[1], idx[0]
	}
	lo, mid, hi := idx[0], idx[1], idx[2]
	if c[hi] > c[lo] {
		c[mid] = ((c[mid] - c[lo]) * s) / (c[hi] - c[lo])
		c[hi] = s
	} else {
		c[mid], c[hi] = 0, 0
	}
	c[lo] = 0
	return c[0], c[1], c[2]
}

// abs32 返回float32绝对值
// 入参: v 输入值
// 返回: float32 绝对值
func abs32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}
