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

package svg

import (
	"bytes"
	"html"

	"github.com/xiaoqidun/gfxgo"
)

// resolvePaint 将gfxgo.Paint解析为SVG fill/stroke属性值与独立透明度
// 入参: paint 着色器
// 返回: string 属性值, float32 透明度, error 序列化错误
func (e *encoder) resolvePaint(paint gfxgo.Paint) (string, float32, error) {
	switch paint.Kind {
	case gfxgo.PaintSolid:
		if paint.Color.A <= 0 {
			return "", 0, nil
		}
		hex, a := formatHexColor(paint.Color)
		return hex, a, nil
	case gfxgo.PaintLinear:
		if paint.Gradient == nil {
			return "", 0, nil
		}
		id := e.defineLinearGradient(paint.Gradient)
		return "url(#" + id + ")", 1, nil
	case gfxgo.PaintRadial:
		if paint.Gradient == nil {
			return "", 0, nil
		}
		id := e.defineRadialGradient(paint.Gradient)
		return "url(#" + id + ")", 1, nil
	case gfxgo.PaintPattern:
		if paint.Pattern == nil {
			return "", 0, nil
		}
		id, err := e.definePattern(paint.Pattern)
		if err != nil || id == "" {
			return "", 0, err
		}
		return "url(#" + id + ")", 1, nil
	case gfxgo.PaintImage:
		if paint.Image == nil || paint.Image.Surface == nil {
			return "", 0, nil
		}
		id, err := e.defineImagePattern(paint.Image)
		if err != nil || id == "" {
			return "", 0, err
		}
		return "url(#" + id + ")", paint.Image.Opacity, nil
	default:
		return "", 0, nil
	}
}

// defineLinearGradient 在defs中去重写出SVG 2线性渐变定义
// 入参: g 渐变参数
// 返回: string 定义ID
func (e *encoder) defineLinearGradient(g *gfxgo.GradientSpec) string {
	var body bytes.Buffer
	body.WriteString(`" gradientUnits="userSpaceOnUse" x1="`)
	body.WriteString(e.fmtNum(g.Start.X))
	body.WriteString(`" y1="`)
	body.WriteString(e.fmtNum(g.Start.Y))
	body.WriteString(`" x2="`)
	body.WriteString(e.fmtNum(g.End.X))
	body.WriteString(`" y2="`)
	body.WriteString(e.fmtNum(g.End.Y))
	body.WriteByte('"')
	e.writeSpreadAttr(&body, g.Spread)
	e.writeGradientTransformAttr(&body, g.Matrix)
	body.WriteByte('>')
	e.writeStops(&body, g.Stops)
	body.WriteString(`</linearGradient>`)
	return e.registerDef(`<linearGradient id="`, body.String())
}

// defineRadialGradient 在defs中去重写出SVG 2双圆径向渐变定义（含fx/fy/fr）
// 入参: g 渐变参数
// 返回: string 定义ID
func (e *encoder) defineRadialGradient(g *gfxgo.GradientSpec) string {
	var body bytes.Buffer
	body.WriteString(`" gradientUnits="userSpaceOnUse" cx="`)
	body.WriteString(e.fmtNum(g.End.X))
	body.WriteString(`" cy="`)
	body.WriteString(e.fmtNum(g.End.Y))
	body.WriteString(`" r="`)
	body.WriteString(e.fmtNum(g.R1))
	body.WriteString(`" fx="`)
	body.WriteString(e.fmtNum(g.Start.X))
	body.WriteString(`" fy="`)
	body.WriteString(e.fmtNum(g.Start.Y))
	body.WriteByte('"')
	if g.R0 > 0 {
		body.WriteString(` fr="`)
		body.WriteString(e.fmtNum(g.R0))
		body.WriteByte('"')
	}
	e.writeSpreadAttr(&body, g.Spread)
	e.writeGradientTransformAttr(&body, g.Matrix)
	body.WriteByte('>')
	e.writeStops(&body, g.Stops)
	body.WriteString(`</radialGradient>`)
	return e.registerDef(`<radialGradient id="`, body.String())
}

// definePattern 在defs中去重写出平铺底纹pattern定义
// 入参: pat 底纹配置
// 返回: string 定义ID, error 导出错误
func (e *encoder) definePattern(pat *gfxgo.PatternSpec) (string, error) {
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
	if w <= 0 || h <= 0 {
		return "", nil
	}
	var inner bytes.Buffer
	if pat.Scene != nil {
		subEnc := e.subEncoder()
		if err := pat.Scene.Play(e.ctx, subEnc); err != nil {
			return "", err
		}
		subEnc.finishFragment()
		inner.Write(subEnc.body.Bytes())
	} else if pat.Surface != nil {
		href, err := e.surfaceHref(pat.Surface)
		if err != nil {
			return "", err
		}
		inner.WriteString(`<image width="`)
		inner.WriteString(e.fmtNum(bounds.Width()))
		inner.WriteString(`" height="`)
		inner.WriteString(e.fmtNum(bounds.Height()))
		inner.WriteString(`" preserveAspectRatio="none" href="`)
		inner.WriteString(html.EscapeString(href))
		inner.WriteString(`"/>`)
	}
	var body bytes.Buffer
	body.WriteString(`" patternUnits="userSpaceOnUse" x="`)
	body.WriteString(e.fmtNum(bounds.Min.X))
	body.WriteString(`" y="`)
	body.WriteString(e.fmtNum(bounds.Min.Y))
	body.WriteString(`" width="`)
	body.WriteString(e.fmtNum(w))
	body.WriteString(`" height="`)
	body.WriteString(e.fmtNum(h))
	body.WriteByte('"')
	if !pat.Matrix.IsZero() && !pat.Matrix.IsIdentity() {
		body.WriteString(` patternTransform="`)
		e.writeMatrixValue(&body, pat.Matrix)
		body.WriteByte('"')
	}
	body.WriteByte('>')
	body.Write(inner.Bytes())
	body.WriteString(`</pattern>`)
	return e.registerDef(`<pattern id="`, body.String()), nil
}

// defineImagePattern 将ImagePaint去重包装为SVG pattern以便应用于任意矢量填充或描边
// 入参: img 图像着色器配置
// 返回: string 定义ID, error 导出错误
func (e *encoder) defineImagePattern(img *gfxgo.ImagePaintSpec) (string, error) {
	href, err := e.surfaceHref(img.Surface)
	if err != nil || href == "" {
		return "", err
	}
	w := e.fmtNum(float64(img.Surface.Width))
	h := e.fmtNum(float64(img.Surface.Height))
	var body bytes.Buffer
	body.WriteString(`" patternUnits="userSpaceOnUse" width="`)
	body.WriteString(w)
	body.WriteString(`" height="`)
	body.WriteString(h)
	body.WriteByte('"')
	if !img.Matrix.IsZero() && !img.Matrix.IsIdentity() {
		body.WriteString(` patternTransform="`)
		e.writeMatrixValue(&body, img.Matrix)
		body.WriteByte('"')
	}
	body.WriteString(`><image width="`)
	body.WriteString(w)
	body.WriteString(`" height="`)
	body.WriteString(h)
	body.WriteString(`" preserveAspectRatio="none" href="`)
	body.WriteString(html.EscapeString(href))
	body.WriteString(`"/></pattern>`)
	return e.registerDef(`<pattern id="`, body.String()), nil
}

// defineClipPath 在defs中去重写出矢量裁剪路径定义
// 入参: path 裁剪路径, rule 填充规则, matrix 变换矩阵
// 返回: string 定义ID
func (e *encoder) defineClipPath(path gfxgo.Path, rule gfxgo.FillRule, matrix gfxgo.Matrix) string {
	d := e.encodePathData(path)
	if d == "" {
		return ""
	}
	var body bytes.Buffer
	body.WriteString(`"><path d="`)
	body.WriteString(d)
	body.WriteByte('"')
	if rule == gfxgo.FillEvenOdd {
		body.WriteString(` clip-rule="evenodd"`)
	}
	e.writeTransformAttr(&body, matrix)
	body.WriteString(`/></clipPath>`)
	return e.registerDef(`<clipPath id="`, body.String())
}

// defineSoftMask 在defs中去重写出SVG 2软蒙版定义（含Alpha/Luminosity模式）
// 入参: mask 软蒙版配置, matrix 图层矩阵
// 返回: string 定义ID, error 导出错误
func (e *encoder) defineSoftMask(mask *gfxgo.SoftMask, matrix gfxgo.Matrix) (string, error) {
	var inner bytes.Buffer
	if mask.Scene != nil {
		subEnc := e.subEncoder()
		if err := mask.Scene.Play(e.ctx, subEnc); err != nil {
			return "", err
		}
		subEnc.finishFragment()
		inner.Write(subEnc.body.Bytes())
	} else if mask.Surface != nil {
		href, err := e.surfaceHref(mask.Surface)
		if err != nil {
			return "", err
		}
		bounds := mask.Bounds
		if bounds.Empty() {
			bounds = gfxgo.RectXYWH(0, 0, float64(mask.Surface.Width), float64(mask.Surface.Height))
		}
		inner.WriteString(`<image x="`)
		inner.WriteString(e.fmtNum(bounds.Min.X))
		inner.WriteString(`" y="`)
		inner.WriteString(e.fmtNum(bounds.Min.Y))
		inner.WriteString(`" width="`)
		inner.WriteString(e.fmtNum(bounds.Width()))
		inner.WriteString(`" height="`)
		inner.WriteString(e.fmtNum(bounds.Height()))
		inner.WriteString(`" preserveAspectRatio="none" href="`)
		inner.WriteString(html.EscapeString(href))
		inner.WriteString(`"/>`)
	}
	var body bytes.Buffer
	body.WriteByte('"')
	if mask.Mode == gfxgo.MaskAlpha {
		body.WriteString(` style="mask-type:alpha"`)
	} else {
		body.WriteString(` style="mask-type:luminance"`)
	}
	totalMat := mulNormMatrix(matrix, mask.Matrix)
	body.WriteString(`><g`)
	e.writeTransformAttr(&body, totalMat)
	body.WriteByte('>')
	body.Write(inner.Bytes())
	body.WriteString(`</g></mask>`)
	return e.registerDef(`<mask id="`, body.String()), nil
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
		buf.WriteString(`<stop offset="`)
		buf.WriteString(e.fmtNum(st.Offset))
		buf.WriteString(`" stop-color="`)
		buf.WriteString(hex)
		buf.WriteByte('"')
		if a < 1-1e-4 {
			buf.WriteString(` stop-opacity="`)
			buf.WriteString(e.fmtNum(float64(a)))
			buf.WriteByte('"')
		}
		buf.WriteString(`/>`)
	}
}

// transformPaint 将图元矩阵左乘到着色器局部矩阵中，供轮廓展开到设备空间后保持渐变与底纹坐标一致
// 入参: paint 源着色器, m 图元变换矩阵
// 返回: gfxgo.Paint 变换后的着色器副本
func transformPaint(paint gfxgo.Paint, m gfxgo.Matrix) gfxgo.Paint {
	if m.IsZero() || m.IsIdentity() {
		return paint
	}
	switch paint.Kind {
	case gfxgo.PaintLinear, gfxgo.PaintRadial, gfxgo.PaintSweep:
		if paint.Gradient != nil {
			g := *paint.Gradient
			g.Matrix = mulNormMatrix(m, g.Matrix)
			paint.Gradient = &g
		}
	case gfxgo.PaintPattern:
		if paint.Pattern != nil {
			pat := *paint.Pattern
			pat.Matrix = mulNormMatrix(m, pat.Matrix)
			paint.Pattern = &pat
		}
	case gfxgo.PaintImage:
		if paint.Image != nil {
			img := *paint.Image
			img.Matrix = mulNormMatrix(m, img.Matrix)
			paint.Image = &img
		}
	}
	return paint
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
