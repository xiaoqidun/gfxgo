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

package svg

import (
	"bytes"
	"math"

	"github.com/xiaoqidun/gfxgo"
)

// resolvePatternTileMetrics 计算底纹图元有效边界与平铺步距，返回ok=false表示无法原生SVG平铺需光栅回退
// 入参: pat 底纹配置
// 返回: gfxgo.Rect 图元有效边界, float64 X步距, float64 Y步距, bool 是否支持原生SVG平铺
func resolvePatternTileMetrics(pat *gfxgo.PatternSpec) (gfxgo.Rect, float64, float64, bool) {
	bounds := pat.Bounds
	if bounds.Empty() && pat.Surface != nil {
		bounds = gfxgo.RectXYWH(0, 0, float64(pat.Surface.Width), float64(pat.Surface.Height))
	}
	w := pat.XStep
	if w <= 0 {
		w = bounds.Width()
	}
	h := pat.YStep
	if h <= 0 {
		h = bounds.Height()
	}
	if w <= 0 || h <= 0 || bounds.Width() > w+1e-3 || bounds.Height() > h+1e-3 {
		return gfxgo.Rect{}, 0, 0, false
	}
	return bounds, w, h, true
}

// isAxisAlignedMatrix 判断仿射矩阵是否保持轴对齐矩形仍为轴对齐矩形
// 入参: m 变换矩阵
// 返回: bool 是否保持轴对齐
func isAxisAlignedMatrix(m gfxgo.Matrix) bool {
	if m.IsZero() || m.IsIdentity() {
		return true
	}
	if !m.IsAffine() {
		return false
	}
	return (math.Abs(m[1]) <= 1e-9 && math.Abs(m[3]) <= 1e-9) || (math.Abs(m[0]) <= 1e-9 && math.Abs(m[4]) <= 1e-9)
}

// needsRasterFallback 判断着色器与当前设备矩阵组合是否超出SVG 2原生矢量表达范围需局部光栅回退
// 入参: paint 着色器, totalMat 设备变换矩阵
// 返回: bool 是否需要局部光栅回退
func needsRasterFallback(paint gfxgo.Paint, totalMat gfxgo.Matrix) bool {
	if !totalMat.IsAffine() && paint.Kind != gfxgo.PaintSolid {
		return true
	}
	switch paint.Kind {
	case gfxgo.PaintMesh, gfxgo.PaintShader, gfxgo.PaintSweep:
		return true
	case gfxgo.PaintLinear, gfxgo.PaintRadial:
		g := paint.Gradient
		if g == nil {
			return false
		}
		if g.Background != nil || g.ExtendStart != g.ExtendEnd || (!g.ExtendStart && !g.ExtendEnd) || g.Spread == gfxgo.SpreadNone {
			return true
		}
		if g.Period > 0 && math.Abs(g.Period-1) > 1e-6 {
			return true
		}
		if !g.Matrix.IsZero() && !g.Matrix.IsAffine() {
			return true
		}
		if len(g.Stops) == 0 && g.Sample == nil {
			return false
		}
		if paint.Kind == gfxgo.PaintRadial && radialNeedsRasterFallback(g) {
			return true
		}
		if gradientInterpNeedsRasterFallback(g) {
			return true
		}
	case gfxgo.PaintPattern:
		pat := paint.Pattern
		if pat == nil || (pat.Scene == nil && pat.Surface == nil) {
			return false
		}
		if _, _, _, ok := resolvePatternTileMetrics(pat); !ok {
			return true
		}
		if !pat.Matrix.IsZero() && !pat.Matrix.IsAffine() {
			return true
		}
	case gfxgo.PaintImage:
		img := paint.Image
		if img == nil || img.Surface == nil {
			return false
		}
		if img.AlphaMask || img.Spread != gfxgo.SpreadRepeat || (!img.Matrix.IsZero() && !img.Matrix.IsAffine()) {
			return true
		}
	}
	return false
}

// radialNeedsRasterFallback 判断双圆径向渐变是否违反SVG 2焦点圆包含与正终点半径约束需局部光栅回退
// 入参: g 径向渐变参数
// 返回: bool 是否需要局部光栅回退
func radialNeedsRasterFallback(g *gfxgo.GradientSpec) bool {
	if !(g.R0 >= 0) || !(g.R1 > 1e-9) || math.IsInf(g.R0, 0) || math.IsInf(g.R1, 0) {
		return true
	}
	if g.R0 >= g.R1 {
		return true
	}
	dist := math.Hypot(g.End.X-g.Start.X, g.End.Y-g.Start.Y)
	if math.IsNaN(dist) || math.IsInf(dist, 0) {
		return true
	}
	return dist+g.R0 >= g.R1*(1-1e-6)
}

// gradientStopsAllOpaque 判断渐变色标是否全部不透明
// 入参: stops 色标序列
// 返回: bool 是否全不透明
func gradientStopsAllOpaque(stops []gfxgo.ColorStop) bool {
	for _, st := range stops {
		if st.Color.A < 1-1e-4 {
			return false
		}
	}
	return true
}

// gradientStopsHaveAlphaTransition 判断相邻渐变色标之间是否存在透明度变化过渡
// 入参: stops 色标序列
// 返回: bool 是否存在透明过渡
func gradientStopsHaveAlphaTransition(stops []gfxgo.ColorStop) bool {
	for i := 1; i < len(stops); i++ {
		if math.Abs(float64(stops[i].Color.A-stops[i-1].Color.A)) > 1e-4 {
			return true
		}
	}
	return false
}

// gradientInterpNeedsRasterFallback 判断渐变插值空间是否超出SVG 2原生表达能力需局部光栅回退
// 入参: g 渐变参数
// 返回: bool 是否需要局部光栅回退
func gradientInterpNeedsRasterFallback(g *gfxgo.GradientSpec) bool {
	if g.Sample != nil || len(g.Stops) < 2 {
		return false
	}
	switch g.Interp {
	case gfxgo.GradientInterpSRGB:
		return false
	case gfxgo.GradientInterpLinear:
		return !gradientStopsAllOpaque(g.Stops)
	case gfxgo.GradientInterpPremul:
		return gradientStopsHaveAlphaTransition(g.Stops)
	case gfxgo.GradientInterpOklab:
		return true
	default:
		return true
	}
}

// isUniformMatrix 判断仿射矩阵是否为等比相似变换（含平移、旋转、镜像与等比缩放）
// 入参: m 变换矩阵
// 返回: bool 是否等比
func isUniformMatrix(m gfxgo.Matrix) bool {
	if m.IsZero() || m.IsIdentity() {
		return true
	}
	if !m.IsAffine() {
		return false
	}
	p := m.AffineParams()
	len1 := math.Hypot(p[0], p[1])
	len2 := math.Hypot(p[2], p[3])
	dot := p[0]*p[2] + p[1]*p[3]
	if len1 == 0 || len2 == 0 {
		return false
	}
	return math.Abs(len1-len2) <= 1e-4*max(len1, len2) && math.Abs(dot) <= 1e-4*len1*len2
}

// maxColorDiff 计算两个颜色四通道最大绝对差值，用于自适应函数渐变色标采样
// 入参: a 颜色A, b 颜色B
// 返回: float64 最大通道差
func maxColorDiff(a, b gfxgo.Color) float64 {
	dr := math.Abs(float64(a.R - b.R))
	dg := math.Abs(float64(a.G - b.G))
	db := math.Abs(float64(a.B - b.B))
	da := math.Abs(float64(a.A - b.A))
	return max(max(dr, dg), max(db, da))
}

// lerpSRGBColor 按参数t在两个非预乘颜色间做分量线性插值，匹配SVG stop sRGB插值行为
// 入参: a 起点颜色, b 终点颜色, t 插值系数[0,1]
// 返回: gfxgo.Color 插值颜色
func lerpSRGBColor(a, b gfxgo.Color, t float64) gfxgo.Color {
	ft := float32(t)
	fu := 1 - ft
	return gfxgo.Color{
		R: a.R*fu + b.R*ft,
		G: a.G*fu + b.G*ft,
		B: a.B*fu + b.B*ft,
		A: a.A*fu + b.A*ft,
	}
}

// sampleGradientStops 将仅含Sample采样回调的渐变自适应采样展开并精简为紧凑ColorStop序列
// 入参: sample 采样函数
// 返回: []gfxgo.ColorStop 展开后的色标序列
func sampleGradientStops(sample func(float64) gfxgo.Color) []gfxgo.ColorStop {
	const initSegs = 16
	const maxDepth = 4
	const splitTol = 1.5 / 255.0
	const mergeTol = 0.5 / 255.0
	raw := make([]gfxgo.ColorStop, 0, 33)
	var subdivide func(t0 float64, c0 gfxgo.Color, t1 float64, c1 gfxgo.Color, depth int)
	subdivide = func(t0 float64, c0 gfxgo.Color, t1 float64, c1 gfxgo.Color, depth int) {
		tm := (t0 + t1) * 0.5
		cm := sample(tm)
		if depth < maxDepth && len(raw) < 128 && maxColorDiff(cm, lerpSRGBColor(c0, c1, 0.5)) > splitTol {
			subdivide(t0, c0, tm, cm, depth+1)
			raw = append(raw, gfxgo.ColorStop{Offset: tm, Color: cm})
			subdivide(tm, cm, t1, c1, depth+1)
		}
	}
	prevT := 0.0
	prevC := sample(0)
	raw = append(raw, gfxgo.ColorStop{Offset: 0, Color: prevC})
	for i := 1; i <= initSegs; i++ {
		t := float64(i) / initSegs
		c := sample(t)
		subdivide(prevT, prevC, t, c, 0)
		raw = append(raw, gfxgo.ColorStop{Offset: t, Color: c})
		prevT, prevC = t, c
	}
	if len(raw) <= 2 {
		return raw
	}
	out := make([]gfxgo.ColorStop, 0, len(raw))
	out = append(out, raw[0])
	for i := 1; i < len(raw)-1; i++ {
		prev := out[len(out)-1]
		next := raw[i+1]
		span := next.Offset - prev.Offset
		if span > 1e-9 {
			frac := (raw[i].Offset - prev.Offset) / span
			if maxColorDiff(raw[i].Color, lerpSRGBColor(prev.Color, next.Color, frac)) <= mergeTol {
				continue
			}
		}
		out = append(out, raw[i])
	}
	out = append(out, raw[len(raw)-1])
	return out
}

// mulNormMatrix 归一化零值矩阵并计算左乘结果
// 入参: a 左矩阵, b 右矩阵
// 返回: gfxgo.Matrix 乘积矩阵
func mulNormMatrix(a, b gfxgo.Matrix) gfxgo.Matrix {
	if a.IsZero() {
		a = gfxgo.Identity()
	}
	if b.IsZero() {
		b = gfxgo.Identity()
	}
	return a.Mul(b)
}

// resolvePaint 将gfxgo.Paint解析为SVG fill/stroke属性值与独立透明度，返回ok=false表示需走光栅回退
// 入参: paint 着色器, totalMat 设备变换矩阵
// 返回: string 属性值, float32 透明度, bool 是否原生矢量编码成功, error 序列化错误
func (e *encoder) resolvePaint(paint gfxgo.Paint, totalMat gfxgo.Matrix) (string, float32, bool, error) {
	switch paint.Kind {
	case gfxgo.PaintSolid:
		if paint.Color.A <= 0 {
			return "", 0, true, nil
		}
		hex, a := formatHexColor(paint.Color)
		return hex, a, true, nil
	case gfxgo.PaintLinear:
		if paint.Gradient == nil {
			return "", 0, true, nil
		}
		id := e.defineLinearGradient(paint.Gradient, totalMat)
		if id == "" {
			return "", 0, true, nil
		}
		return "url(#" + id + ")", 1, true, nil
	case gfxgo.PaintRadial:
		if paint.Gradient == nil {
			return "", 0, true, nil
		}
		id := e.defineRadialGradient(paint.Gradient, totalMat)
		if id == "" {
			return "", 0, true, nil
		}
		return "url(#" + id + ")", 1, true, nil
	case gfxgo.PaintPattern:
		if paint.Pattern == nil {
			return "", 0, true, nil
		}
		id, ok, err := e.definePattern(paint.Pattern, totalMat)
		if err != nil || !ok {
			return "", 0, false, err
		}
		if id == "" {
			return "", 0, true, nil
		}
		return "url(#" + id + ")", 1, true, nil
	case gfxgo.PaintImage:
		if paint.Image == nil || paint.Image.Surface == nil {
			return "", 0, true, nil
		}
		id, err := e.defineImagePattern(paint.Image, totalMat)
		if err != nil || id == "" {
			return "", 0, true, err
		}
		return "url(#" + id + ")", paint.Image.Opacity, true, nil
	default:
		return "", 0, false, nil
	}
}

// defineLinearGradient 在defs中去重写出SVG 2线性渐变定义，优先使用Sample采样并支持变换叠加
// 入参: g 渐变参数, totalMat 设备变换矩阵
// 返回: string 定义ID
func (e *encoder) defineLinearGradient(g *gfxgo.GradientSpec, totalMat gfxgo.Matrix) string {
	var stops []gfxgo.ColorStop
	if g.Sample != nil {
		stops = sampleGradientStops(g.Sample)
	} else {
		stops = g.Stops
	}
	if len(stops) == 0 {
		return ""
	}
	mat := mulNormMatrix(totalMat, g.Matrix)
	var body bytes.Buffer
	body.WriteString(`" gradientUnits="userSpaceOnUse" x1="`)
	e.writeNum(&body, g.Start.X)
	body.WriteString(`" y1="`)
	e.writeNum(&body, g.Start.Y)
	body.WriteString(`" x2="`)
	e.writeNum(&body, g.End.X)
	body.WriteString(`" y2="`)
	e.writeNum(&body, g.End.Y)
	body.WriteByte('"')
	e.writeSpreadAttr(&body, g.Spread)
	if g.Sample == nil && g.Interp == gfxgo.GradientInterpLinear && gradientStopsAllOpaque(stops) {
		body.WriteString(` color-interpolation="linearRGB"`)
	}
	e.writeGradientTransformAttr(&body, mat)
	body.WriteByte('>')
	e.writeStops(&body, stops)
	body.WriteString(`</linearGradient>`)
	return e.registerDef(`<linearGradient id="`, body.String())
}

// defineRadialGradient 在defs中去重写出SVG 2双圆径向渐变定义，优先使用Sample采样并支持fx/fy/fr
// 入参: g 渐变参数, totalMat 设备变换矩阵
// 返回: string 定义ID
func (e *encoder) defineRadialGradient(g *gfxgo.GradientSpec, totalMat gfxgo.Matrix) string {
	var stops []gfxgo.ColorStop
	if g.Sample != nil {
		stops = sampleGradientStops(g.Sample)
	} else {
		stops = g.Stops
	}
	if len(stops) == 0 {
		return ""
	}
	mat := mulNormMatrix(totalMat, g.Matrix)
	var body bytes.Buffer
	body.WriteString(`" gradientUnits="userSpaceOnUse" cx="`)
	e.writeNum(&body, g.End.X)
	body.WriteString(`" cy="`)
	e.writeNum(&body, g.End.Y)
	body.WriteString(`" r="`)
	e.writeNum(&body, g.R1)
	body.WriteString(`" fx="`)
	e.writeNum(&body, g.Start.X)
	body.WriteString(`" fy="`)
	e.writeNum(&body, g.Start.Y)
	body.WriteByte('"')
	if g.R0 > 0 {
		body.WriteString(` fr="`)
		e.writeNum(&body, g.R0)
		body.WriteByte('"')
	}
	e.writeSpreadAttr(&body, g.Spread)
	if g.Sample == nil && g.Interp == gfxgo.GradientInterpLinear && gradientStopsAllOpaque(stops) {
		body.WriteString(` color-interpolation="linearRGB"`)
	}
	e.writeGradientTransformAttr(&body, mat)
	body.WriteByte('>')
	e.writeStops(&body, stops)
	body.WriteString(`</radialGradient>`)
	return e.registerDef(`<radialGradient id="`, body.String())
}

// definePattern 在defs中去重写出平铺底纹pattern定义，步距大于Bounds时自动裁剪防留白泄露
// 入参: pat 底纹配置, totalMat 设备变换矩阵
// 返回: string 定义ID, bool 是否可原生表达, error 导出错误
func (e *encoder) definePattern(pat *gfxgo.PatternSpec, totalMat gfxgo.Matrix) (string, bool, error) {
	if pat.Scene == nil && pat.Surface == nil {
		return "", true, nil
	}
	bounds, w, h, ok := resolvePatternTileMetrics(pat)
	if !ok {
		return "", false, nil
	}
	var inner bytes.Buffer
	if pat.Scene != nil {
		subRoot := gfxgo.Identity()
		if bounds.Min.X != 0 || bounds.Min.Y != 0 {
			subRoot = gfxgo.Translate(-bounds.Min.X, -bounds.Min.Y)
		}
		subW, subH := w, h
		needBoundsClip := !bounds.Empty() && (w > bounds.Width()+1e-3 || h > bounds.Height()+1e-3)
		if needBoundsClip {
			subW, subH = bounds.Width(), bounds.Height()
		}
		subEnc := e.subEncoder(subRoot, subW, subH)
		if err := subEnc.encodeScene(pat.Scene, nil); err != nil {
			return "", false, err
		}
		if needBoundsClip && subEnc.body.Len() > 0 {
			var cp gfxgo.PathBuilder
			cp.AddRect(gfxgo.RectXYWH(0, 0, bounds.Width(), bounds.Height()))
			if clipID, _ := e.defineClipPath(cp.Build(), gfxgo.FillNonZero, gfxgo.Identity()); clipID != "" {
				inner.WriteString(`<g clip-path="url(#`)
				inner.WriteString(clipID)
				inner.WriteString(`)">`)
				inner.Write(subEnc.body.Bytes())
				inner.WriteString(`</g>`)
			} else {
				inner.Write(subEnc.body.Bytes())
			}
		} else {
			inner.Write(subEnc.body.Bytes())
		}
	} else if pat.Surface != nil {
		href, err := e.surfaceHref(pat.Surface)
		if err != nil {
			return "", false, err
		}
		if href == "" {
			return "", true, nil
		}
		inner.WriteString(`<image width="`)
		e.writeNum(&inner, bounds.Width())
		inner.WriteString(`" height="`)
		e.writeNum(&inner, bounds.Height())
		inner.WriteString(`" preserveAspectRatio="none" href="`)
		inner.WriteString(xmlEscaper.Replace(href))
		inner.WriteByte('"')
		if pat.Filter == gfxgo.FilterNearest {
			inner.WriteString(` image-rendering="pixelated"`)
		}
		inner.WriteString(`/>`)
	}
	mat := mulNormMatrix(totalMat, pat.Matrix)
	var body bytes.Buffer
	body.WriteString(`" patternUnits="userSpaceOnUse" x="`)
	e.writeNum(&body, bounds.Min.X)
	body.WriteString(`" y="`)
	e.writeNum(&body, bounds.Min.Y)
	body.WriteString(`" width="`)
	e.writeNum(&body, w)
	body.WriteString(`" height="`)
	e.writeNum(&body, h)
	body.WriteByte('"')
	if !mat.IsIdentity() {
		body.WriteString(` patternTransform="`)
		e.writeMatrixValue(&body, mat)
		body.WriteByte('"')
	}
	body.WriteByte('>')
	body.Write(inner.Bytes())
	body.WriteString(`</pattern>`)
	return e.registerDef(`<pattern id="`, body.String()), true, nil
}

// defineImagePattern 将重复平铺ImagePaint去重包装为SVG pattern以便应用于任意矢量填充或描边
// 入参: img 图像着色器配置, totalMat 设备变换矩阵
// 返回: string 定义ID, error 导出错误
func (e *encoder) defineImagePattern(img *gfxgo.ImagePaintSpec, totalMat gfxgo.Matrix) (string, error) {
	if img.Spread != gfxgo.SpreadRepeat || img.Opacity <= 0 {
		return "", nil
	}
	href, err := e.surfaceHref(img.Surface)
	if err != nil || href == "" {
		return "", err
	}
	mat := mulNormMatrix(totalMat, img.Matrix)
	w := e.fmtNum(float64(img.Surface.Width))
	h := e.fmtNum(float64(img.Surface.Height))
	var body bytes.Buffer
	body.WriteString(`" patternUnits="userSpaceOnUse" width="`)
	body.WriteString(w)
	body.WriteString(`" height="`)
	body.WriteString(h)
	body.WriteByte('"')
	if !mat.IsIdentity() {
		body.WriteString(` patternTransform="`)
		e.writeMatrixValue(&body, mat)
		body.WriteByte('"')
	}
	body.WriteString(`><image width="`)
	body.WriteString(w)
	body.WriteString(`" height="`)
	body.WriteString(h)
	body.WriteString(`" preserveAspectRatio="none" href="`)
	body.WriteString(xmlEscaper.Replace(href))
	body.WriteByte('"')
	if img.Filter == gfxgo.FilterNearest {
		body.WriteString(` image-rendering="pixelated"`)
	}
	body.WriteString(`/></pattern>`)
	return e.registerDef(`<pattern id="`, body.String()), nil
}

// defineClipPath 在defs中去重写出设备空间矢量裁剪路径定义并返回其包围盒
// 入参: path 裁剪路径, rule 填充规则, totalMat 设备变换矩阵
// 返回: string 定义ID, gfxgo.Rect 设备空间裁剪包围盒
func (e *encoder) defineClipPath(path gfxgo.Path, rule gfxgo.FillRule, totalMat gfxgo.Matrix) (string, gfxgo.Rect) {
	devPath := path
	if !totalMat.IsIdentity() {
		devPath = path.Transform(totalMat)
	}
	d := e.encodePathBytes(devPath)
	if len(d) == 0 {
		return "", gfxgo.Rect{}
	}
	var body bytes.Buffer
	body.WriteString(`"><path d="`)
	body.Write(d)
	body.WriteByte('"')
	if rule == gfxgo.FillEvenOdd {
		body.WriteString(` clip-rule="evenodd"`)
	}
	body.WriteString(`/></clipPath>`)
	return e.registerDef(`<clipPath id="`, body.String()), devPath.Bounds()
}

// defineSoftMask 在defs中去重写出SVG 2软蒙版定义，支持maskUnits、Backdrop、Transfer与安全局部光栅回退
// 入参: mask 软蒙版配置, layerMat 图层设备矩阵, clipBounds 可选图层设备裁剪包围盒
// 返回: string 定义ID, bool 是否应隐藏整层（空蒙版或越界不可见）, error 导出或取消错误
func (e *encoder) defineSoftMask(mask *gfxgo.SoftMask, layerMat gfxgo.Matrix, clipBounds gfxgo.Rect) (string, bool, error) {
	if err := e.ctx.Err(); err != nil {
		return "", false, err
	}
	if mask.Scene == nil && mask.Surface == nil {
		return "", true, nil
	}
	if mask.Scene == nil && (mask.Surface.Width <= 0 || mask.Surface.Height <= 0) {
		return "", true, nil
	}
	totalMat := mulNormMatrix(layerMat, mask.Matrix)
	maskRect := e.resolveSoftMaskRect(mask, totalMat, clipBounds)
	if maskRect.Empty() {
		if mask.Transfer != nil && mask.Transfer(0) > 1e-4 {
			baseRect := e.viewportRect()
			if !clipBounds.Empty() {
				if baseRect.Empty() {
					baseRect = clipBounds
				} else {
					baseRect = baseRect.Intersect(clipBounds)
				}
			}
			if !baseRect.Empty() {
				return e.defineRasterSoftMaskInRect(mask, totalMat, baseRect)
			}
		}
		return "", true, nil
	}
	if mask.Scene != nil && mask.Scene.Empty() && mask.Backdrop.A <= 0 {
		if mask.Transfer == nil || mask.Transfer(0) <= 1e-4 {
			return "", true, nil
		}
	}
	needRaster := mask.Transfer != nil || mask.Mode == gfxgo.MaskLuminosityBT601 || !totalMat.IsAffine()
	if needRaster {
		return e.defineRasterSoftMaskInRect(mask, totalMat, maskRect)
	}
	var inner bytes.Buffer
	if mask.Backdrop.A > 0 {
		hex, a := formatHexColor(mask.Backdrop)
		inner.WriteString(`<rect x="`)
		e.writeNum(&inner, maskRect.Min.X)
		inner.WriteString(`" y="`)
		e.writeNum(&inner, maskRect.Min.Y)
		inner.WriteString(`" width="`)
		e.writeNum(&inner, maskRect.Width())
		inner.WriteString(`" height="`)
		e.writeNum(&inner, maskRect.Height())
		inner.WriteString(`" fill="`)
		inner.WriteString(hex)
		inner.WriteByte('"')
		if a < 1-1e-4 {
			inner.WriteString(` fill-opacity="`)
			e.writeNum(&inner, float64(a))
			inner.WriteByte('"')
		}
		inner.WriteString(`/>`)
	}
	if mask.Scene != nil {
		subEnc := e.subEncoderRect(totalMat, maskRect)
		if err := subEnc.encodeScene(mask.Scene, nil); err != nil {
			return "", false, err
		}
		inner.Write(subEnc.body.Bytes())
	} else if mask.Surface != nil {
		href, err := e.surfaceHref(mask.Surface)
		if err != nil {
			return "", false, err
		}
		if href == "" {
			return "", true, nil
		}
		bounds := mask.Bounds
		if bounds.Empty() {
			bounds = gfxgo.RectXYWH(0, 0, float64(mask.Surface.Width), float64(mask.Surface.Height))
		}
		inner.WriteString(`<g`)
		e.writeTransformAttr(&inner, totalMat)
		inner.WriteString(`><image x="`)
		e.writeNum(&inner, bounds.Min.X)
		inner.WriteString(`" y="`)
		e.writeNum(&inner, bounds.Min.Y)
		inner.WriteString(`" width="`)
		e.writeNum(&inner, bounds.Width())
		inner.WriteString(`" height="`)
		e.writeNum(&inner, bounds.Height())
		inner.WriteString(`" preserveAspectRatio="none" href="`)
		inner.WriteString(xmlEscaper.Replace(href))
		inner.WriteString(`"/></g>`)
	}
	var body bytes.Buffer
	body.WriteString(`" maskUnits="userSpaceOnUse" x="`)
	e.writeNum(&body, maskRect.Min.X)
	body.WriteString(`" y="`)
	e.writeNum(&body, maskRect.Min.Y)
	body.WriteString(`" width="`)
	e.writeNum(&body, maskRect.Width())
	body.WriteString(`" height="`)
	e.writeNum(&body, maskRect.Height())
	body.WriteByte('"')
	if mask.Mode == gfxgo.MaskAlpha {
		body.WriteString(` style="mask-type:alpha"`)
	} else {
		body.WriteString(` style="mask-type:luminance"`)
	}
	body.WriteByte('>')
	if !mask.Bounds.Empty() && !isAxisAlignedMatrix(totalMat) && inner.Len() > 0 {
		var bp gfxgo.PathBuilder
		bp.AddRect(mask.Bounds)
		if clipID, _ := e.defineClipPath(bp.Build(), gfxgo.FillNonZero, totalMat); clipID != "" {
			body.WriteString(`<g clip-path="url(#`)
			body.WriteString(clipID)
			body.WriteString(`)">`)
			body.Write(inner.Bytes())
			body.WriteString(`</g>`)
		} else {
			body.Write(inner.Bytes())
		}
	} else {
		body.Write(inner.Bytes())
	}
	body.WriteString(`</mask>`)
	return e.registerDef(`<mask id="`, body.String()), false, nil
}

// resolveSoftMaskRect 计算软蒙版在设备视口空间中的有效边界矩形
// 入参: mask 软蒙版配置, totalMat 蒙版设备矩阵, clipBounds 可选图层设备裁剪框
// 返回: gfxgo.Rect 有效设备矩形
func (e *encoder) resolveSoftMaskRect(mask *gfxgo.SoftMask, totalMat gfxgo.Matrix, clipBounds gfxgo.Rect) gfxgo.Rect {
	rect := e.viewportRect()
	bounded := !rect.Empty()
	if !mask.Bounds.Empty() {
		mb := mask.Bounds.Transform(totalMat)
		if bounded {
			rect = rect.Intersect(mb)
		} else {
			rect = mb
			bounded = true
		}
	} else if !bounded {
		if mask.Scene != nil && !mask.Scene.Empty() {
			rect = mask.Scene.Bounds().Transform(totalMat)
			bounded = true
		} else if mask.Surface != nil && mask.Surface.Width > 0 && mask.Surface.Height > 0 {
			rect = gfxgo.RectXYWH(0, 0, float64(mask.Surface.Width), float64(mask.Surface.Height)).Transform(totalMat)
			bounded = true
		}
	}
	if !clipBounds.Empty() {
		if bounded {
			rect = rect.Intersect(clipBounds)
		} else {
			rect = clipBounds
		}
	}
	return rect
}

// defineRasterSoftMaskInRect 在指定设备矩形内将复杂软蒙版局部光栅化为紧凑Alpha蒙版
// 入参: mask 软蒙版配置, totalMat 蒙版设备矩阵, maskRect 目标设备矩形
// 返回: string 定义ID, bool 是否应隐藏整层, error 导出或取消错误
func (e *encoder) defineRasterSoftMaskInRect(mask *gfxgo.SoftMask, totalMat gfxgo.Matrix, maskRect gfxgo.Rect) (string, bool, error) {
	if maskRect.Empty() {
		return "", true, nil
	}
	pxW, pxH, _ := e.computeFallbackRasterDims(maskRect)
	if pxW <= 0 || pxH <= 0 {
		return "", true, nil
	}
	sx := float64(pxW) / maskRect.Width()
	sy := float64(pxH) / maskRect.Height()
	xf := gfxgo.Scale(sx, sy).Mul(gfxgo.Translate(-maskRect.Min.X, -maskRect.Min.Y))
	smCopy := *mask
	smCopy.Matrix = totalMat
	rec := gfxgo.NewRecorder()
	rec.PushLayer(gfxgo.LayerSpec{Mask: &smCopy})
	var pb gfxgo.PathBuilder
	pb.AddRect(maskRect)
	rec.Fill(pb.Build(), gfxgo.FillNonZero, gfxgo.Solid(gfxgo.White))
	rec.PopLayer()
	var surf *gfxgo.Surface
	var err error
	pooled := e.opts.ImageHref == nil
	if pooled {
		surf, err = gfxgo.AcquireSurface(pxW, pxH, gfxgo.PixelRGBA8Premul, gfxgo.SRGB())
	} else {
		surf, err = gfxgo.NewSurface(pxW, pxH, gfxgo.PixelRGBA8Premul, gfxgo.SRGB())
	}
	if err != nil {
		return "", false, err
	}
	if pooled {
		defer surf.Release()
	}
	if err := gfxgo.Render(e.ctx, rec.Finish(), surf, gfxgo.RenderOptions{
		Transform: xf,
		Limits:    e.opts.FallbackLimits,
	}); err != nil {
		return "", false, err
	}
	var href string
	if e.opts.ImageHref != nil {
		href, err = e.opts.ImageHref(surf)
		if err != nil {
			return "", false, err
		}
		if href == "" {
			return "", true, nil
		}
	} else {
		maskImg, err := buildCompactMaskImage(e.ctx, surf, 255, 255, 255, 1)
		if err != nil {
			return "", false, err
		}
		href, err = encodeImagePNGDataURI(e.ctx, e.ensurePNGEncoder(), maskImg, false)
		if err != nil {
			return "", false, err
		}
	}
	var body bytes.Buffer
	body.WriteString(`" maskUnits="userSpaceOnUse" x="`)
	e.writeNum(&body, maskRect.Min.X)
	body.WriteString(`" y="`)
	e.writeNum(&body, maskRect.Min.Y)
	body.WriteString(`" width="`)
	e.writeNum(&body, maskRect.Width())
	body.WriteString(`" height="`)
	e.writeNum(&body, maskRect.Height())
	body.WriteString(`" style="mask-type:alpha"><image x="`)
	e.writeNum(&body, maskRect.Min.X)
	body.WriteString(`" y="`)
	e.writeNum(&body, maskRect.Min.Y)
	body.WriteString(`" width="`)
	e.writeNum(&body, maskRect.Width())
	body.WriteString(`" height="`)
	e.writeNum(&body, maskRect.Height())
	body.WriteString(`" preserveAspectRatio="none" href="`)
	body.WriteString(xmlEscaper.Replace(href))
	body.WriteString(`"/></mask>`)
	return e.registerDef(`<mask id="`, body.String()), false, nil
}

// writeSpreadAttr 写出渐变延展属性
// 入参: buf 目标缓冲, spread 延展模式
func (e *encoder) writeSpreadAttr(buf *bytes.Buffer, spread gfxgo.SpreadMode) {
	switch spread {
	case gfxgo.SpreadReflect:
		buf.WriteString(` spreadMethod="reflect"`)
	case gfxgo.SpreadRepeat:
		buf.WriteString(` spreadMethod="repeat"`)
	}
}

// writeGradientTransformAttr 写出渐变变换矩阵属性
// 入参: buf 目标缓冲, m 变换矩阵
func (e *encoder) writeGradientTransformAttr(buf *bytes.Buffer, m gfxgo.Matrix) {
	if m.IsZero() || m.IsIdentity() {
		return
	}
	buf.WriteString(` gradientTransform="`)
	e.writeMatrixValue(buf, m)
	buf.WriteByte('"')
}

// writeStops 写出渐变色标列表
// 入参: buf 目标缓冲, stops 色标切片
func (e *encoder) writeStops(buf *bytes.Buffer, stops []gfxgo.ColorStop) {
	for _, st := range stops {
		hex, a := formatHexColor(st.Color)
		off := st.Offset
		if math.IsNaN(off) || off < 0 {
			off = 0
		} else if off > 1 {
			off = 1
		}
		buf.WriteString(`<stop offset="`)
		e.writeNum(buf, off)
		buf.WriteString(`" stop-color="`)
		buf.WriteString(hex)
		buf.WriteByte('"')
		if a < 1-1e-4 {
			buf.WriteString(` stop-opacity="`)
			e.writeNum(buf, float64(a))
			buf.WriteByte('"')
		}
		buf.WriteString(`/>`)
	}
}
