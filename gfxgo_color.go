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
	"image/color"
	"math"
	"reflect"
)

// 色域原色枚举
const (
	PrimariesSRGB ColorPrimaries = iota
	PrimariesDisplayP3
	PrimariesRec2020
)

// 传递函数枚举与ITU-R BT.2020传递函数标准常数
const (
	TransferSRGB TransferFunction = iota
	TransferLinear
	TransferGamma
	TransferPQ
	TransferHLG
	TransferRec2020
	rec2020Alpha = 1.09929682680944
	rec2020Beta  = 0.018053968510807
)

// 渲染意图枚举
const (
	IntentPerceptual RenderingIntent = iota
	IntentRelativeColorimetric
	IntentSaturation
	IntentAbsoluteColorimetric
)

// 常用预定义颜色变量与sRGB/Rec.2020线性转换加速查找表
var (
	Transparent        = Color{0, 0, 0, 0}
	Black              = Color{0, 0, 0, 1}
	White              = Color{1, 1, 1, 1}
	srgbToLinearLUT    [257]float32
	linearToSRGBLUT    [4098]float32
	rec2020ToLinearLUT [257]float32
	linearToRec2020LUT [4098]float32
)

// Color 表示无界非预乘浮点颜色，兼容sRGB、广色域与HDR扩展范围
type Color struct {
	R, G, B, A float32
}

// ColorPrimaries 表示ITU-T H.273(CICP)兼容色域原色定义
type ColorPrimaries uint8

// TransferFunction 表示ITU-T H.273(CICP)兼容光电传递特性
type TransferFunction uint8

// RenderingIntent 表示ICC色彩渲染意图
type RenderingIntent uint8

// ColorTransform 定义可插拔ICC或自定义色彩空间与线性sRGB的双向转换接口
type ColorTransform interface {
	ToLinearSRGB(components []float64, intent RenderingIntent) ([3]float64, error)
	FromLinearSRGB(rgb [3]float64, intent RenderingIntent) ([]float64, error)
}

// ColorSpace 描述图形色彩空间的原色、传递函数、Gamma指数与可选外部变换
type ColorSpace struct {
	Primaries ColorPrimaries
	Transfer  TransferFunction
	Gamma     float64
	Transform ColorTransform
}

// init 预计算sRGB与Rec.2020线性亮度双向转换查找表
func init() {
	for i := range 256 {
		v := float64(i) / 255.0
		srgbToLinearLUT[i] = float32(srgbToLinear(v))
		rec2020ToLinearLUT[i] = float32(rec2020ToLinear(v))
	}
	srgbToLinearLUT[256] = 1
	rec2020ToLinearLUT[256] = 1
	for i := range 4097 {
		v := float64(i) / 4096.0
		linearToSRGBLUT[i] = float32(linearToSRGB(v))
		linearToRec2020LUT[i] = float32(linearToRec2020(v))
	}
	linearToSRGBLUT[4097] = 1
	linearToRec2020LUT[4097] = 1
}

// SRGB 返回标准sRGB色彩空间
// 返回: ColorSpace sRGB色彩空间
func SRGB() ColorSpace {
	return ColorSpace{Primaries: PrimariesSRGB, Transfer: TransferSRGB}
}

// LinearSRGB 返回线性sRGB色彩空间
// 返回: ColorSpace 线性sRGB色彩空间
func LinearSRGB() ColorSpace {
	return ColorSpace{Primaries: PrimariesSRGB, Transfer: TransferLinear}
}

// GammaColorSpace 返回自定义纯幂Gamma色彩空间，无效Gamma回退为sRGB
// 入参: gamma 伽马指数
// 返回: ColorSpace 色彩空间
func GammaColorSpace(gamma float64) ColorSpace {
	if gamma <= 0 || math.IsNaN(gamma) || math.IsInf(gamma, 0) {
		return SRGB()
	}
	return ColorSpace{Primaries: PrimariesSRGB, Transfer: TransferGamma, Gamma: gamma}
}

// DisplayP3 返回Display P3广色域色彩空间
// 返回: ColorSpace Display P3色彩空间
func DisplayP3() ColorSpace {
	return ColorSpace{Primaries: PrimariesDisplayP3, Transfer: TransferSRGB}
}

// Rec2020 返回Rec.2020广色域色彩空间
// 返回: ColorSpace Rec.2020色彩空间
func Rec2020() ColorSpace {
	return ColorSpace{Primaries: PrimariesRec2020, Transfer: TransferRec2020}
}

// PQColorSpace 返回BT.2100 PQ HDR色彩空间
// 返回: ColorSpace PQ HDR色彩空间
func PQColorSpace() ColorSpace {
	return ColorSpace{Primaries: PrimariesRec2020, Transfer: TransferPQ}
}

// HLGColorSpace 返回BT.2100 HLG HDR色彩空间
// 返回: ColorSpace HLG HDR色彩空间
func HLGColorSpace() ColorSpace {
	return ColorSpace{Primaries: PrimariesRec2020, Transfer: TransferHLG}
}

// RGBA8 从非预乘八位通道构造Color
// 入参: r 红, g 绿, b 蓝, a 透明度
// 返回: Color 浮点颜色
func RGBA8(r, g, b, a uint8) Color {
	return Color{
		R: float32(r) / 255.0,
		G: float32(g) / 255.0,
		B: float32(b) / 255.0,
		A: float32(a) / 255.0,
	}
}

// FromPremulRGBA 从预乘八位color.RGBA还原为非预乘Color
// 入参: c 预乘RGBA颜色
// 返回: Color 浮点颜色
func FromPremulRGBA(c color.RGBA) Color {
	if c.A == 0 {
		return Transparent
	}
	a := float32(c.A) / 255.0
	inv := 1.0 / float32(c.A)
	return Color{R: float32(c.R) * inv, G: float32(c.G) * inv, B: float32(c.B) * inv, A: a}
}

// FromStdColor 从Go标准库color.Color构造非预乘Color
// 入参: c 标准库颜色接口
// 返回: Color 浮点颜色
func FromStdColor(c color.Color) Color {
	if c == nil {
		return Transparent
	}
	switch v := c.(type) {
	case color.NRGBA:
		return RGBA8(v.R, v.G, v.B, v.A)
	case color.RGBA:
		return FromPremulRGBA(v)
	case color.NRGBA64:
		return Color{R: float32(v.R) / 65535.0, G: float32(v.G) / 65535.0, B: float32(v.B) / 65535.0, A: float32(v.A) / 65535.0}
	case color.RGBA64:
		if v.A == 0 {
			return Transparent
		}
		inv := 1.0 / float32(v.A)
		return Color{R: float32(v.R) * inv, G: float32(v.G) * inv, B: float32(v.B) * inv, A: float32(v.A) / 65535.0}
	}
	r, g, b, a := c.RGBA()
	if a == 0 {
		return Transparent
	}
	inv := 1.0 / float32(a)
	return Color{R: float32(r) * inv, G: float32(g) * inv, B: float32(b) * inv, A: float32(a) / 65535.0}
}

// ToneMapHDR 对超出SDR范围的线性HDR颜色执行平滑高光压缩色调映射
// 入参: c 线性HDR颜色, peakNits 峰值亮度（0采用1000）
// 返回: Color 映射到SDR范围的线性颜色
func ToneMapHDR(c Color, peakNits float64) Color {
	if c.R >= 0 && c.R <= 1 && c.G >= 0 && c.G <= 1 && c.B >= 0 && c.B <= 1 {
		return c
	}
	if !(c.R > 1 || c.G > 1 || c.B > 1) {
		return Color{R: clampUnit32(c.R), G: clampUnit32(c.G), B: clampUnit32(c.B), A: c.A}
	}
	scale := peakNits / 203.0
	if !(scale > 1) {
		scale = 4.926
	}
	lum := 0.2126*float64(c.R) + 0.7152*float64(c.G) + 0.0722*float64(c.B)
	if !(lum > 1e-6) {
		return Color{R: clampUnit32(c.R), G: clampUnit32(c.G), B: clampUnit32(c.B), A: c.A}
	}
	mapped := lum * (1 + lum/(scale*scale)) / (1 + lum)
	gain := float32(mapped / lum)
	return Color{R: clampUnit32(c.R * gain), G: clampUnit32(c.G * gain), B: clampUnit32(c.B * gain), A: c.A}
}

// sameColorSpace 安全判断两个色彩空间是否等价，对不可比较自定义Transform保守返回false
// 入参: a 色彩空间A, b 色彩空间B
// 返回: bool 是否等价
func sameColorSpace(a, b ColorSpace) bool {
	if a.Transform == nil && b.Transform == nil {
		return a == b
	}
	return sameColorSpaceSlow(a, b)
}

// sameColorSpaceSlow 安全比对含自定义ColorTransform的色彩空间，不可比较类型保守返回false
// 入参: a 色彩空间A, b 色彩空间B
// 返回: bool 是否等价
//
//go:noinline
func sameColorSpaceSlow(a, b ColorSpace) (eq bool) {
	if a.Primaries != b.Primaries || a.Transfer != b.Transfer || a.Gamma != b.Gamma || a.Transform == nil || b.Transform == nil {
		return false
	}
	ta := reflect.TypeOf(a.Transform)
	if ta != reflect.TypeOf(b.Transform) || !ta.Comparable() {
		return false
	}
	defer func() {
		if recover() != nil {
			eq = false
		}
	}()
	return a.Transform == b.Transform
}

// decodeTransfer 按传递函数将编码分量解码为线性亮度
// 入参: cs 色彩空间, v 编码分量
// 返回: float64 线性分量
func decodeTransfer(cs ColorSpace, v float64) float64 {
	switch cs.Transfer {
	case TransferLinear:
		return v
	case TransferGamma:
		if cs.Gamma <= 0 || math.IsNaN(cs.Gamma) || math.IsInf(cs.Gamma, 0) {
			return srgbToLinear(v)
		}
		if v < 0 {
			return -math.Pow(-v, cs.Gamma)
		}
		return math.Pow(v, cs.Gamma)
	case TransferPQ:
		return pqToLinear(v)
	case TransferHLG:
		return hlgToLinear(v)
	case TransferRec2020:
		return rec2020ToLinear(v)
	default:
		return srgbToLinear(v)
	}
}

// encodeTransfer 按传递函数将线性亮度编码为目标空间分量
// 入参: cs 色彩空间, v 线性分量
// 返回: float64 编码分量
func encodeTransfer(cs ColorSpace, v float64) float64 {
	switch cs.Transfer {
	case TransferLinear:
		return v
	case TransferGamma:
		if cs.Gamma <= 0 || math.IsNaN(cs.Gamma) || math.IsInf(cs.Gamma, 0) {
			return linearToSRGB(v)
		}
		inv := 1.0 / cs.Gamma
		if v < 0 {
			return -math.Pow(-v, inv)
		}
		return math.Pow(v, inv)
	case TransferPQ:
		return linearToPQ(v)
	case TransferHLG:
		return linearToHLG(v)
	case TransferRec2020:
		return linearToRec2020(v)
	default:
		return linearToSRGB(v)
	}
}

// srgbToLinearFast 通过256段查找表与线性插值快速将[0,1]内sRGB分量解码为线性亮度，越界回退精确公式
// 入参: v sRGB分量
// 返回: float32 线性分量
func srgbToLinearFast(v float32) float32 {
	if v >= 0 && v <= 1 {
		f := v * 255
		i := int(f)
		t := f - float32(i)
		a := srgbToLinearLUT[i]
		return a + (srgbToLinearLUT[i+1]-a)*t
	}
	return float32(srgbToLinear(float64(v)))
}

// linearToSRGBFast 通过4096段查找表与线性插值快速将[0,1]内线性亮度编码为sRGB分量，暗部与越界使用精确公式
// 入参: v 线性分量
// 返回: float32 sRGB分量
func linearToSRGBFast(v float32) float32 {
	if v >= 0 && v <= 1 {
		if v <= 0.0031308 {
			return v * 12.92
		}
		if v == 1 {
			return 1
		}
		f := v * 4096
		i := int(f)
		t := f - float32(i)
		a := linearToSRGBLUT[i]
		return a + (linearToSRGBLUT[i+1]-a)*t
	}
	return float32(linearToSRGB(float64(v)))
}

// srgbToLinear 按IEC 61966-2-1将sRGB分量解码为线性亮度（保留负值扩展）
// 入参: v sRGB分量
// 返回: float64 线性分量
func srgbToLinear(v float64) float64 {
	if v < 0 {
		return -srgbToLinear(-v)
	}
	if v <= 0.04045 {
		return v / 12.92
	}
	return math.Pow((v+0.055)/1.055, 2.4)
}

// linearToSRGB 按IEC 61966-2-1将线性亮度编码为sRGB分量（保留负值扩展）
// 入参: v 线性分量
// 返回: float64 sRGB分量
func linearToSRGB(v float64) float64 {
	if v < 0 {
		return -linearToSRGB(-v)
	}
	if v <= 0.0031308 {
		return 12.92 * v
	}
	return 1.055*math.Pow(v, 1.0/2.4) - 0.055
}

// rec2020ToLinearFast 通过256段查找表与线性插值快速将[0,1]内ITU-R BT.2020分量解码为线性亮度，暗部与越界使用精确公式
// 入参: v BT.2020分量
// 返回: float32 线性分量
func rec2020ToLinearFast(v float32) float32 {
	if v >= 0 && v <= 1 {
		if v < float32(4.5*rec2020Beta) {
			return v / 4.5
		}
		if v == 1 {
			return 1
		}
		f := v * 255
		i := int(f)
		t := f - float32(i)
		a := rec2020ToLinearLUT[i]
		return a + (rec2020ToLinearLUT[i+1]-a)*t
	}
	return float32(rec2020ToLinear(float64(v)))
}

// linearToRec2020Fast 通过4096段查找表与线性插值快速将[0,1]内线性亮度编码为ITU-R BT.2020分量，暗部与越界使用精确公式
// 入参: v 线性分量
// 返回: float32 BT.2020分量
func linearToRec2020Fast(v float32) float32 {
	if v >= 0 && v <= 1 {
		if v < float32(rec2020Beta) {
			return v * 4.5
		}
		if v == 1 {
			return 1
		}
		f := v * 4096
		i := int(f)
		t := f - float32(i)
		a := linearToRec2020LUT[i]
		return a + (linearToRec2020LUT[i+1]-a)*t
	}
	return float32(linearToRec2020(float64(v)))
}

// rec2020ToLinear 按ITU-R BT.2020标准将编码分量解码为线性亮度（保留负值扩展）
// 入参: v BT.2020分量
// 返回: float64 线性分量
func rec2020ToLinear(v float64) float64 {
	if v < 0 {
		return -rec2020ToLinear(-v)
	}
	if v < 4.5*rec2020Beta {
		return v / 4.5
	}
	return math.Pow((v+(rec2020Alpha-1))/rec2020Alpha, 1.0/0.45)
}

// linearToRec2020 按ITU-R BT.2020标准将线性亮度编码为BT.2020分量（保留负值扩展）
// 入参: v 线性分量
// 返回: float64 BT.2020分量
func linearToRec2020(v float64) float64 {
	if v < 0 {
		return -linearToRec2020(-v)
	}
	if v < rec2020Beta {
		return 4.5 * v
	}
	return rec2020Alpha*math.Pow(v, 0.45) - (rec2020Alpha - 1)
}

// pqToLinear 按ITU-R BT.2100将PQ信号解码为相对203nit的线性亮度
// 入参: v PQ信号
// 返回: float64 线性亮度
func pqToLinear(v float64) float64 {
	if v <= 0 {
		return 0
	}
	const m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
	p := math.Pow(v, 1.0/m2)
	num := max(p-c1, 0)
	den := c2 - c3*p
	if den <= 0 {
		return 10000.0 / 203.0
	}
	return math.Pow(num/den, 1.0/m1) * (10000.0 / 203.0)
}

// linearToPQ 按ITU-R BT.2100将相对203nit线性亮度编码为PQ信号
// 入参: v 线性亮度
// 返回: float64 PQ信号
func linearToPQ(v float64) float64 {
	if v <= 0 {
		return 0
	}
	const m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
	y := math.Pow(v*(203.0/10000.0), m1)
	return math.Pow((c1+c2*y)/(1+c3*y), m2)
}

// hlgToLinear 按ITU-R BT.2100将HLG信号解码为线性亮度
// 入参: v HLG信号
// 返回: float64 线性亮度
func hlgToLinear(v float64) float64 {
	if v <= 0 {
		return 0
	}
	const a, b, c = 0.17883277, 0.28466892, 0.55991073
	if v <= 0.5 {
		return v * v / 3.0
	}
	return (math.Exp((v-c)/a) + b) / 12.0
}

// linearToHLG 按ITU-R BT.2100将线性亮度编码为HLG信号
// 入参: v 线性亮度
// 返回: float64 HLG信号
func linearToHLG(v float64) float64 {
	if v <= 0 {
		return 0
	}
	const a, b, c = 0.17883277, 0.28466892, 0.55991073
	if v <= 1.0/12.0 {
		return math.Sqrt(3.0 * v)
	}
	return a*math.Log(12.0*v-b) + c
}

// primariesToLinearSRGB 将广色域线性RGB转换到线性sRGB
// 入参: p 源色域, r 红, g 绿, b 蓝
// 返回: float64 红, float64 绿, float64 蓝
func primariesToLinearSRGB(p ColorPrimaries, r, g, b float64) (float64, float64, float64) {
	switch p {
	case PrimariesDisplayP3:
		return 1.2249401*r - 0.2249404*g, -0.0420569*r + 1.0420571*g, -0.0196376*r - 0.0786361*g + 1.0982735*b
	case PrimariesRec2020:
		return 1.6604910*r - 0.5876411*g - 0.0728499*b, -0.1245505*r + 1.1328999*g - 0.0083494*b, -0.0181508*r - 0.1005789*g + 1.1187297*b
	default:
		return r, g, b
	}
}

// linearSRGBToPrimaries 将线性sRGB转换到目标色域线性RGB
// 入参: p 目标色域, r 红, g 绿, b 蓝
// 返回: float64 红, float64 绿, float64 蓝
func linearSRGBToPrimaries(p ColorPrimaries, r, g, b float64) (float64, float64, float64) {
	switch p {
	case PrimariesDisplayP3:
		return 0.8224621*r + 0.1775380*g, 0.0331941*r + 0.9668058*g, 0.0170827*r + 0.0723974*g + 0.9105199*b
	case PrimariesRec2020:
		return 0.6274039*r + 0.3292830*g + 0.0433131*b, 0.0690973*r + 0.9195404*g + 0.0113623*b, 0.0163914*r + 0.0880133*g + 0.8955953*b
	default:
		return r, g, b
	}
}

// linearSRGBToOklab 将线性sRGB转换为Oklab坐标
// 入参: r 红, g 绿, b 蓝
// 返回: float64 L, float64 a, float64 b
func linearSRGBToOklab(r, g, b float64) (float64, float64, float64) {
	l := math.Cbrt(0.4122214708*r + 0.5363325363*g + 0.0514459929*b)
	m := math.Cbrt(0.2119034982*r + 0.6806995451*g + 0.1073969566*b)
	s := math.Cbrt(0.0883024619*r + 0.2817188376*g + 0.6299787005*b)
	return 0.2104542553*l + 0.7936177850*m - 0.0040720468*s,
		1.9779984951*l - 2.4285922050*m + 0.4505937099*s,
		0.0259040371*l + 0.7827717662*m - 0.8086757660*s
}

// oklabToLinearSRGB 将Oklab坐标转换回线性sRGB
// 入参: L 亮度, a 绿红轴, b 蓝黄轴
// 返回: float64 红, float64 绿, float64 蓝
func oklabToLinearSRGB(L, a, b float64) (float64, float64, float64) {
	l := L + 0.3963377774*a + 0.2158037573*b
	m := L - 0.1055613458*a - 0.0638541728*b
	s := L - 0.0894841775*a - 1.2914855480*b
	l, m, s = l*l*l, m*m*m, s*s*s
	return +4.0767416621*l - 3.3077115913*m + 0.2309699292*s,
		-1.2684380046*l + 2.6097574011*m - 0.3413193965*s,
		-0.0041960863*l - 0.7034186147*m + 1.7076147010*s
}

// clampUnit32 将float32裁剪至[0,1]区间
// 入参: v 输入值
// 返回: float32 裁剪结果
func clampUnit32(v float32) float32 {
	if !(v > 0) {
		return 0
	}
	if v >= 1 {
		return 1
	}
	return v
}

// clampByte 将浮点数值四舍五入并裁剪为uint8
// 入参: v 浮点值
// 返回: uint8 八位整数
func clampByte(v float64) uint8 {
	if !(v > 0) {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(v + 0.5)
}

// clampUint16 将浮点数值四舍五入并裁剪为uint16
// 入参: v 浮点值
// 返回: uint16 十六位整数
func clampUint16(v float64) uint16 {
	if !(v > 0) {
		return 0
	}
	if v >= 65535 {
		return 65535
	}
	return uint16(v + 0.5)
}

// WithAlpha 返回替换透明度后的颜色副本
// 入参: a 新透明度
// 返回: Color 颜色副本
func (c Color) WithAlpha(a float32) Color {
	c.A = clampUnit32(a)
	return c
}

// MulAlpha 返回按比例缩放透明度后的颜色副本
// 入参: factor 透明度乘子
// 返回: Color 颜色副本
func (c Color) MulAlpha(factor float32) Color {
	c.A = clampUnit32(c.A * factor)
	return c
}

// Premul 返回预乘透明度后的浮点颜色
// 返回: Color 预乘颜色
func (c Color) Premul() Color {
	a := clampUnit32(c.A)
	return Color{R: c.R * a, G: c.G * a, B: c.B * a, A: a}
}

// ToRGBA8 将非预乘颜色量化为预乘八位color.RGBA
// 返回: color.RGBA 预乘八位颜色
func (c Color) ToRGBA8() color.RGBA {
	a := clampUnit32(c.A)
	return color.RGBA{
		R: clampByte(float64(c.R*a) * 255.0),
		G: clampByte(float64(c.G*a) * 255.0),
		B: clampByte(float64(c.B*a) * 255.0),
		A: clampByte(float64(a) * 255.0),
	}
}

// ToNRGBA8 将非预乘颜色量化为八位color.NRGBA
// 返回: color.NRGBA 非预乘八位颜色
func (c Color) ToNRGBA8() color.NRGBA {
	return color.NRGBA{
		R: clampByte(float64(c.R) * 255.0),
		G: clampByte(float64(c.G) * 255.0),
		B: clampByte(float64(c.B) * 255.0),
		A: clampByte(float64(c.A) * 255.0),
	}
}

// ToRGBA64 将非预乘颜色量化为预乘十六位color.RGBA64
// 返回: color.RGBA64 预乘十六位颜色
func (c Color) ToRGBA64() color.RGBA64 {
	a := clampUnit32(c.A)
	return color.RGBA64{
		R: clampUint16(float64(c.R*a) * 65535.0),
		G: clampUint16(float64(c.G*a) * 65535.0),
		B: clampUint16(float64(c.B*a) * 65535.0),
		A: clampUint16(float64(a) * 65535.0),
	}
}

// Lerp 在预乘空间内按因子t线性插值到目标颜色
// 入参: other 目标颜色, t 插值因子
// 返回: Color 非预乘插值颜色
func (c Color) Lerp(other Color, t float32) Color {
	u := 1 - t
	a := c.A*u + other.A*t
	if a <= 1e-7 {
		return Transparent
	}
	inv := 1 / a
	return Color{
		R: (c.R*c.A*u + other.R*other.A*t) * inv,
		G: (c.G*c.A*u + other.G*other.A*t) * inv,
		B: (c.B*c.A*u + other.B*other.A*t) * inv,
		A: a,
	}
}

// LerpOklab 按CSS Color 4规范在预乘Alpha的Oklab感知均匀空间内插值到目标颜色
// 入参: other 目标颜色, t 插值因子
// 返回: Color 感知均匀插值颜色
func (c Color) LerpOklab(other Color, t float32) Color {
	ft := float64(t)
	fu := 1 - ft
	w1 := float64(clampUnit32(c.A)) * fu
	w2 := float64(clampUnit32(other.A)) * ft
	alpha := w1 + w2
	if alpha <= 1e-7 {
		return Transparent
	}
	l1, a1, b1 := linearSRGBToOklab(srgbToLinear(float64(c.R)), srgbToLinear(float64(c.G)), srgbToLinear(float64(c.B)))
	l2, a2, b2 := linearSRGBToOklab(srgbToLinear(float64(other.R)), srgbToLinear(float64(other.G)), srgbToLinear(float64(other.B)))
	inv := 1 / alpha
	r, g, b := oklabToLinearSRGB((l1*w1+l2*w2)*inv, (a1*w1+a2*w2)*inv, (b1*w1+b2*w2)*inv)
	return Color{
		R: float32(linearToSRGB(r)),
		G: float32(linearToSRGB(g)),
		B: float32(linearToSRGB(b)),
		A: float32(alpha),
	}
}

// IsLinear 判断色彩空间是否为线性sRGB
// 返回: bool 是否为线性sRGB
func (cs ColorSpace) IsLinear() bool {
	return cs.Transform == nil && cs.Primaries == PrimariesSRGB && cs.Transfer == TransferLinear
}

// IsSRGB 判断色彩空间是否为标准sRGB
// 返回: bool 是否为标准sRGB
func (cs ColorSpace) IsSRGB() bool {
	return cs.Transform == nil && cs.Primaries == PrimariesSRGB && cs.Transfer == TransferSRGB
}

// ToLinear 将当前色彩空间下的非预乘颜色转换到线性sRGB
// 入参: c 源色彩空间颜色
// 返回: Color 线性sRGB颜色
func (cs ColorSpace) ToLinear(c Color) Color {
	if cs.IsLinear() {
		return c
	}
	if cs.IsSRGB() {
		return Color{R: srgbToLinearFast(c.R), G: srgbToLinearFast(c.G), B: srgbToLinearFast(c.B), A: c.A}
	}
	if cs.Transform != nil {
		in := [3]float64{float64(c.R), float64(c.G), float64(c.B)}
		if rgb, err := cs.Transform.ToLinearSRGB(in[:], IntentRelativeColorimetric); err == nil {
			return Color{R: float32(rgb[0]), G: float32(rgb[1]), B: float32(rgb[2]), A: c.A}
		}
	}
	var r, g, b float64
	if cs.Transfer == TransferRec2020 {
		r, g, b = float64(rec2020ToLinearFast(c.R)), float64(rec2020ToLinearFast(c.G)), float64(rec2020ToLinearFast(c.B))
	} else {
		r, g, b = decodeTransfer(cs, float64(c.R)), decodeTransfer(cs, float64(c.G)), decodeTransfer(cs, float64(c.B))
	}
	r, g, b = primariesToLinearSRGB(cs.Primaries, r, g, b)
	return Color{R: float32(r), G: float32(g), B: float32(b), A: c.A}
}

// FromLinear 将线性sRGB非预乘颜色转换到当前色彩空间
// 入参: c 线性sRGB颜色
// 返回: Color 目标色彩空间颜色
func (cs ColorSpace) FromLinear(c Color) Color {
	if cs.IsLinear() {
		return c
	}
	if cs.IsSRGB() {
		return Color{R: linearToSRGBFast(c.R), G: linearToSRGBFast(c.G), B: linearToSRGBFast(c.B), A: c.A}
	}
	if cs.Transform != nil {
		if comps, err := cs.Transform.FromLinearSRGB([3]float64{float64(c.R), float64(c.G), float64(c.B)}, IntentRelativeColorimetric); err == nil && len(comps) >= 3 {
			return Color{R: float32(comps[0]), G: float32(comps[1]), B: float32(comps[2]), A: c.A}
		}
	}
	r, g, b := linearSRGBToPrimaries(cs.Primaries, float64(c.R), float64(c.G), float64(c.B))
	if cs.Transfer == TransferRec2020 {
		return Color{R: linearToRec2020Fast(float32(r)), G: linearToRec2020Fast(float32(g)), B: linearToRec2020Fast(float32(b)), A: c.A}
	}
	return Color{R: float32(encodeTransfer(cs, r)), G: float32(encodeTransfer(cs, g)), B: float32(encodeTransfer(cs, b)), A: c.A}
}
