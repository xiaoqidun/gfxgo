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

// defineLinearGradient 在defs中写出SVG 2线性渐变定义
// 入参: g 渐变参数
// 返回: string 定义ID
func (e *encoder) defineLinearGradient(g *gfxgo.GradientSpec) string {
	id := e.allocDefID()
	e.defs.WriteString(`<linearGradient id="`)
	e.defs.WriteString(id)
	e.defs.WriteString(`" gradientUnits="userSpaceOnUse" x1="`)
	e.defs.WriteString(e.fmtNum(g.Start.X))
	e.defs.WriteString(`" y1="`)
	e.defs.WriteString(e.fmtNum(g.Start.Y))
	e.defs.WriteString(`" x2="`)
	e.defs.WriteString(e.fmtNum(g.End.X))
	e.defs.WriteString(`" y2="`)
	e.defs.WriteString(e.fmtNum(g.End.Y))
	e.defs.WriteByte('"')
	e.writeSpreadAttr(&e.defs, g.Spread)
	e.writeGradientTransformAttr(&e.defs, g.Matrix)
	e.defs.WriteByte('>')
	e.writeStops(&e.defs, g.Stops)
	e.defs.WriteString(`</linearGradient>`)
	return id
}

// defineRadialGradient 在defs中写出SVG 2双圆径向渐变定义（含fx/fy/fr）
// 入参: g 渐变参数
// 返回: string 定义ID
func (e *encoder) defineRadialGradient(g *gfxgo.GradientSpec) string {
	id := e.allocDefID()
	e.defs.WriteString(`<radialGradient id="`)
	e.defs.WriteString(id)
	e.defs.WriteString(`" gradientUnits="userSpaceOnUse" cx="`)
	e.defs.WriteString(e.fmtNum(g.End.X))
	e.defs.WriteString(`" cy="`)
	e.defs.WriteString(e.fmtNum(g.End.Y))
	e.defs.WriteString(`" r="`)
	e.defs.WriteString(e.fmtNum(g.R1))
	e.defs.WriteString(`" fx="`)
	e.defs.WriteString(e.fmtNum(g.Start.X))
	e.defs.WriteString(`" fy="`)
	e.defs.WriteString(e.fmtNum(g.Start.Y))
	e.defs.WriteByte('"')
	if g.R0 > 0 {
		e.defs.WriteString(` fr="`)
		e.defs.WriteString(e.fmtNum(g.R0))
		e.defs.WriteByte('"')
	}
	e.writeSpreadAttr(&e.defs, g.Spread)
	e.writeGradientTransformAttr(&e.defs, g.Matrix)
	e.defs.WriteByte('>')
	e.writeStops(&e.defs, g.Stops)
	e.defs.WriteString(`</radialGradient>`)
	return id
}

// definePattern 在defs中写出平铺底纹pattern定义
// 入参: pat 底纹配置
// 返回: string 定义ID, error 导出错误
func (e *encoder) definePattern(pat *gfxgo.PatternSpec) (string, error) {
	w := pat.XStep
	if w <= 0 {
		w = pat.Bounds.Width()
	}
	h := pat.YStep
	if h <= 0 {
		h = pat.Bounds.Height()
	}
	if w <= 0 || h <= 0 {
		return "", nil
	}
	id := e.allocDefID()
	var inner bytes.Buffer
	if pat.Scene != nil {
		subEnc := &encoder{ctx: e.ctx, opts: e.opts, prec: e.prec, nextDefID: e.nextDefID}
		if err := pat.Scene.Play(e.ctx, subEnc); err != nil {
			return "", err
		}
		if subEnc.defs.Len() > 0 {
			e.defs.Write(subEnc.defs.Bytes())
		}
		inner.Write(subEnc.body.Bytes())
		e.nextDefID = subEnc.nextDefID
	} else if pat.Surface != nil {
		href, err := e.surfaceHref(pat.Surface)
		if err != nil {
			return "", err
		}
		inner.WriteString(`<image width="`)
		inner.WriteString(e.fmtNum(pat.Bounds.Width()))
		inner.WriteString(`" height="`)
		inner.WriteString(e.fmtNum(pat.Bounds.Height()))
		inner.WriteString(`" preserveAspectRatio="none" href="`)
		inner.WriteString(html.EscapeString(href))
		inner.WriteString(`"/>`)
	}
	e.defs.WriteString(`<pattern id="`)
	e.defs.WriteString(id)
	e.defs.WriteString(`" patternUnits="userSpaceOnUse" x="`)
	e.defs.WriteString(e.fmtNum(pat.Bounds.Min.X))
	e.defs.WriteString(`" y="`)
	e.defs.WriteString(e.fmtNum(pat.Bounds.Min.Y))
	e.defs.WriteString(`" width="`)
	e.defs.WriteString(e.fmtNum(w))
	e.defs.WriteString(`" height="`)
	e.defs.WriteString(e.fmtNum(h))
	e.defs.WriteByte('"')
	if !pat.Matrix.IsZero() && !pat.Matrix.IsIdentity() {
		e.defs.WriteString(` patternTransform="`)
		e.writeMatrixValue(&e.defs, pat.Matrix)
		e.defs.WriteByte('"')
	}
	e.defs.WriteByte('>')
	e.defs.Write(inner.Bytes())
	e.defs.WriteString(`</pattern>`)
	return id, nil
}

// defineImagePattern 将ImagePaint包装为SVG pattern以便应用于任意矢量填充或描边
// 入参: img 图像着色器配置
// 返回: string 定义ID, error 导出错误
func (e *encoder) defineImagePattern(img *gfxgo.ImagePaintSpec) (string, error) {
	href, err := e.surfaceHref(img.Surface)
	if err != nil || href == "" {
		return "", err
	}
	id := e.allocDefID()
	w := e.fmtNum(float64(img.Surface.Width))
	h := e.fmtNum(float64(img.Surface.Height))
	e.defs.WriteString(`<pattern id="`)
	e.defs.WriteString(id)
	e.defs.WriteString(`" patternUnits="userSpaceOnUse" width="`)
	e.defs.WriteString(w)
	e.defs.WriteString(`" height="`)
	e.defs.WriteString(h)
	e.defs.WriteByte('"')
	if !img.Matrix.IsZero() && !img.Matrix.IsIdentity() {
		e.defs.WriteString(` patternTransform="`)
		e.writeMatrixValue(&e.defs, img.Matrix)
		e.defs.WriteByte('"')
	}
	e.defs.WriteString(`><image width="`)
	e.defs.WriteString(w)
	e.defs.WriteString(`" height="`)
	e.defs.WriteString(h)
	e.defs.WriteString(`" preserveAspectRatio="none" href="`)
	e.defs.WriteString(html.EscapeString(href))
	e.defs.WriteString(`"/></pattern>`)
	return id, nil
}

// defineClipPath 在defs中写出矢量裁剪路径定义
// 入参: path 裁剪路径, rule 填充规则, matrix 变换矩阵
// 返回: string 定义ID
func (e *encoder) defineClipPath(path gfxgo.Path, rule gfxgo.FillRule, matrix gfxgo.Matrix) string {
	d := e.encodePathData(path)
	if d == "" {
		return ""
	}
	id := e.allocDefID()
	e.defs.WriteString(`<clipPath id="`)
	e.defs.WriteString(id)
	e.defs.WriteString(`"><path d="`)
	e.defs.WriteString(d)
	e.defs.WriteByte('"')
	if rule == gfxgo.FillEvenOdd {
		e.defs.WriteString(` clip-rule="evenodd"`)
	}
	e.writeTransformAttr(&e.defs, matrix)
	e.defs.WriteString(`/></clipPath>`)
	return id
}

// defineSoftMask 在defs中写出SVG 2软蒙版定义（含Alpha/Luminosity模式）
// 入参: mask 软蒙版配置, matrix 图层矩阵
// 返回: string 定义ID, error 导出错误
func (e *encoder) defineSoftMask(mask *gfxgo.SoftMask, matrix gfxgo.Matrix) (string, error) {
	id := e.allocDefID()
	var inner bytes.Buffer
	if mask.Scene != nil {
		subEnc := &encoder{ctx: e.ctx, opts: e.opts, prec: e.prec, nextDefID: e.nextDefID}
		if err := mask.Scene.Play(e.ctx, subEnc); err != nil {
			return "", err
		}
		if subEnc.defs.Len() > 0 {
			e.defs.Write(subEnc.defs.Bytes())
		}
		inner.Write(subEnc.body.Bytes())
		e.nextDefID = subEnc.nextDefID
	} else if mask.Surface != nil {
		href, err := e.surfaceHref(mask.Surface)
		if err != nil {
			return "", err
		}
		inner.WriteString(`<image x="`)
		inner.WriteString(e.fmtNum(mask.Bounds.Min.X))
		inner.WriteString(`" y="`)
		inner.WriteString(e.fmtNum(mask.Bounds.Min.Y))
		inner.WriteString(`" width="`)
		inner.WriteString(e.fmtNum(mask.Bounds.Width()))
		inner.WriteString(`" height="`)
		inner.WriteString(e.fmtNum(mask.Bounds.Height()))
		inner.WriteString(`" preserveAspectRatio="none" href="`)
		inner.WriteString(html.EscapeString(href))
		inner.WriteString(`"/>`)
	}
	e.defs.WriteString(`<mask id="`)
	e.defs.WriteString(id)
	e.defs.WriteByte('"')
	if mask.Mode == gfxgo.MaskAlpha {
		e.defs.WriteString(` style="mask-type:alpha"`)
	} else {
		e.defs.WriteString(` style="mask-type:luminance"`)
	}
	e.defs.WriteString(`><g`)
	e.writeTransformAttr(&e.defs, matrix)
	e.defs.WriteByte('>')
	e.defs.Write(inner.Bytes())
	e.defs.WriteString(`</g></mask>`)
	return id, nil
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
