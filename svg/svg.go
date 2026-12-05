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
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"html"
	"image/png"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/xiaoqidun/gfxgo"
)

// Options 配置SVG 2矢量导出尺寸、单位、精度、元数据与资源外置钩子
type Options struct {
	Width     float64
	Height    float64
	Unit      string
	Precision int
	Metadata  string
	ImageHref func(surface *gfxgo.Surface) (string, error)
}

// Encode 将不可变gfxgo.Scene序列化为紧凑SVG 2矢量文档
// 入参: ctx 取消Context, scene 源场景, w 输出流, opts 导出选项
// 返回: error 导出或取消错误
func Encode(ctx context.Context, scene *gfxgo.Scene, w io.Writer, opts Options) error {
	if w == nil {
		return gfxgo.ErrInvalid
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	prec := opts.Precision
	if prec <= 0 {
		prec = 3
	}
	width, height := opts.Width, opts.Height
	if (width <= 0 || height <= 0) && scene != nil {
		b := scene.Bounds()
		if width <= 0 {
			width = max(b.Max.X, 0)
		}
		if height <= 0 {
			height = max(b.Max.Y, 0)
		}
	}
	enc := &encoder{
		ctx:  ctx,
		opts: opts,
		prec: prec,
	}
	if scene != nil {
		if err := scene.Play(ctx, enc); err != nil {
			return err
		}
	}
	bw := bufio.NewWriterSize(w, 32<<10)
	_, _ = bw.WriteString(`<svg xmlns="http://www.w3.org/2000/svg" width="`)
	_, _ = bw.WriteString(enc.fmtNum(width))
	_, _ = bw.WriteString(opts.Unit)
	_, _ = bw.WriteString(`" height="`)
	_, _ = bw.WriteString(enc.fmtNum(height))
	_, _ = bw.WriteString(opts.Unit)
	_, _ = bw.WriteString(`" viewBox="0 0 `)
	_, _ = bw.WriteString(enc.fmtNum(width))
	_ = bw.WriteByte(' ')
	_, _ = bw.WriteString(enc.fmtNum(height))
	_, _ = bw.WriteString(`">`)
	if opts.Metadata != "" {
		_, _ = bw.WriteString(opts.Metadata)
	}
	if enc.defs.Len() > 0 {
		_, _ = bw.WriteString(`<defs>`)
		_, _ = bw.Write(enc.defs.Bytes())
		_, _ = bw.WriteString(`</defs>`)
	}
	_, _ = bw.Write(enc.body.Bytes())
	_, _ = bw.WriteString(`</svg>`)
	return bw.Flush()
}

// encoder 实现gfxgo.Target Interface，单遍构建SVG 2 defs定义区与正文图元流
type encoder struct {
	ctx        context.Context
	opts       Options
	prec       int
	nextDefID  int
	defs       bytes.Buffer
	body       bytes.Buffer
	layerDepth int
	tagStack   []string
}

// allocDefID 分配文档内唯一defs元素编号
// 返回: string 定义ID
func (e *encoder) allocDefID() string {
	e.nextDefID++
	return "d" + strconv.Itoa(e.nextDefID)
}

// Fill 输出矢量路径填充元素
// 入参: path 路径, rule 填充规则, matrix 变换矩阵, paint 着色器
// 返回: error 导出错误
func (e *encoder) Fill(path gfxgo.Path, rule gfxgo.FillRule, matrix gfxgo.Matrix, paint gfxgo.Paint) error {
	if path.Empty() {
		return nil
	}
	fillAttr, opacity, err := e.resolvePaint(paint)
	if err != nil || fillAttr == "" {
		return err
	}
	d := e.encodePathData(path)
	if d == "" {
		return nil
	}
	e.body.WriteString(`<path d="`)
	e.body.WriteString(d)
	e.body.WriteString(`" fill="`)
	e.body.WriteString(fillAttr)
	e.body.WriteByte('"')
	if opacity < 1-1e-4 {
		e.body.WriteString(` fill-opacity="`)
		e.body.WriteString(e.fmtNum(float64(opacity)))
		e.body.WriteByte('"')
	}
	if rule == gfxgo.FillEvenOdd {
		e.body.WriteString(` fill-rule="evenodd"`)
	}
	e.writeTransformAttr(&e.body, matrix)
	e.body.WriteString(`/>`)
	return nil
}

// Stroke 输出矢量路径描边元素，含独立线帽或内外对齐时自动展开为填充轮廓保证一致
// 入参: path 路径, style 描边样式, matrix 变换矩阵, paint 着色器
// 返回: error 导出错误
func (e *encoder) Stroke(path gfxgo.Path, style gfxgo.StrokeStyle, matrix gfxgo.Matrix, paint gfxgo.Paint) error {
	if path.Empty() {
		return nil
	}
	if style.Align != gfxgo.AlignCenter || style.HasStartCap || style.HasEndCap || style.HasDashCap {
		outlined, err := gfxgo.StrokePath(path, style)
		if err != nil {
			return err
		}
		return e.Fill(outlined, gfxgo.FillNonZero, matrix, paint)
	}
	strokeAttr, opacity, err := e.resolvePaint(paint)
	if err != nil || strokeAttr == "" {
		return err
	}
	d := e.encodePathData(path)
	if d == "" {
		return nil
	}
	e.body.WriteString(`<path d="`)
	e.body.WriteString(d)
	e.body.WriteString(`" fill="none" stroke="`)
	e.body.WriteString(strokeAttr)
	e.body.WriteString(`" stroke-width="`)
	e.body.WriteString(e.fmtNum(style.Width))
	e.body.WriteByte('"')
	if opacity < 1-1e-4 {
		e.body.WriteString(` stroke-opacity="`)
		e.body.WriteString(e.fmtNum(float64(opacity)))
		e.body.WriteByte('"')
	}
	if style.Hairline {
		e.body.WriteString(` vector-effect="non-scaling-stroke"`)
	}
	switch style.Cap {
	case gfxgo.CapRound:
		e.body.WriteString(` stroke-linecap="round"`)
	case gfxgo.CapSquare:
		e.body.WriteString(` stroke-linecap="square"`)
	}
	switch style.Join {
	case gfxgo.JoinRound:
		e.body.WriteString(` stroke-linejoin="round"`)
	case gfxgo.JoinBevel:
		e.body.WriteString(` stroke-linejoin="bevel"`)
	case gfxgo.JoinMiterClip:
		e.body.WriteString(` stroke-linejoin="miter-clip"`)
	case gfxgo.JoinArcs:
		e.body.WriteString(` stroke-linejoin="arcs"`)
	}
	if style.MiterLimit > 0 && math.Abs(style.MiterLimit-4) > 1e-4 {
		e.body.WriteString(` stroke-miterlimit="`)
		e.body.WriteString(e.fmtNum(style.MiterLimit))
		e.body.WriteByte('"')
	}
	if len(style.Dashes) > 0 {
		e.body.WriteString(` stroke-dasharray="`)
		for i, v := range style.Dashes {
			if i > 0 {
				e.body.WriteByte(' ')
			}
			e.body.WriteString(e.fmtNum(v))
		}
		e.body.WriteByte('"')
		if math.Abs(style.DashOffset) > 1e-6 {
			e.body.WriteString(` stroke-dashoffset="`)
			e.body.WriteString(e.fmtNum(style.DashOffset))
			e.body.WriteByte('"')
		}
	}
	e.writeTransformAttr(&e.body, matrix)
	e.body.WriteString(`/>`)
	return nil
}

// DrawImage 输出SVG 2图像元素（使用标准href而非废弃xlink:href）
// 入参: surface 图像表面, dst 目标区域, matrix 变换矩阵, filter 重采样模式, opacity 透明度
// 返回: error 导出错误
func (e *encoder) DrawImage(surface *gfxgo.Surface, dst gfxgo.Rect, matrix gfxgo.Matrix, filter gfxgo.FilterMode, opacity float32) error {
	if surface == nil || dst.Empty() || opacity <= 0 {
		return nil
	}
	href, err := e.surfaceHref(surface)
	if err != nil || href == "" {
		return err
	}
	e.body.WriteString(`<image x="`)
	e.body.WriteString(e.fmtNum(dst.Min.X))
	e.body.WriteString(`" y="`)
	e.body.WriteString(e.fmtNum(dst.Min.Y))
	e.body.WriteString(`" width="`)
	e.body.WriteString(e.fmtNum(dst.Width()))
	e.body.WriteString(`" height="`)
	e.body.WriteString(e.fmtNum(dst.Height()))
	e.body.WriteString(`" preserveAspectRatio="none" href="`)
	e.body.WriteString(html.EscapeString(href))
	e.body.WriteByte('"')
	if filter == gfxgo.FilterNearest {
		e.body.WriteString(` image-rendering="pixelated"`)
	}
	if opacity < 1-1e-4 {
		e.body.WriteString(` opacity="`)
		e.body.WriteString(e.fmtNum(float64(opacity)))
		e.body.WriteByte('"')
	}
	e.writeTransformAttr(&e.body, matrix)
	e.body.WriteString(`/>`)
	return nil
}

// DrawMask 将Alpha掩码转为带SVG mask的染色矩形写出
// 入参: mask 掩码表面, dst 目标区域, matrix 变换矩阵, paint 填充着色器
// 返回: error 导出错误
func (e *encoder) DrawMask(mask *gfxgo.Surface, dst gfxgo.Rect, matrix gfxgo.Matrix, paint gfxgo.Paint) error {
	if mask == nil || dst.Empty() {
		return nil
	}
	href, err := e.surfaceHref(mask)
	if err != nil || href == "" {
		return err
	}
	maskID := e.allocDefID()
	e.defs.WriteString(`<mask id="`)
	e.defs.WriteString(maskID)
	e.defs.WriteString(`"><image x="`)
	e.defs.WriteString(e.fmtNum(dst.Min.X))
	e.defs.WriteString(`" y="`)
	e.defs.WriteString(e.fmtNum(dst.Min.Y))
	e.defs.WriteString(`" width="`)
	e.defs.WriteString(e.fmtNum(dst.Width()))
	e.defs.WriteString(`" height="`)
	e.defs.WriteString(e.fmtNum(dst.Height()))
	e.defs.WriteString(`" preserveAspectRatio="none" href="`)
	e.defs.WriteString(html.EscapeString(href))
	e.defs.WriteString(`"/></mask>`)
	fillAttr, opacity, err := e.resolvePaint(paint)
	if err != nil || fillAttr == "" {
		return err
	}
	e.body.WriteString(`<rect x="`)
	e.body.WriteString(e.fmtNum(dst.Min.X))
	e.body.WriteString(`" y="`)
	e.body.WriteString(e.fmtNum(dst.Min.Y))
	e.body.WriteString(`" width="`)
	e.body.WriteString(e.fmtNum(dst.Width()))
	e.body.WriteString(`" height="`)
	e.body.WriteString(e.fmtNum(dst.Height()))
	e.body.WriteString(`" fill="`)
	e.body.WriteString(fillAttr)
	e.body.WriteString(`" mask="url(#`)
	e.body.WriteString(maskID)
	e.body.WriteString(`)"`)
	if opacity < 1-1e-4 {
		e.body.WriteString(` fill-opacity="`)
		e.body.WriteString(e.fmtNum(float64(opacity)))
		e.body.WriteByte('"')
	}
	e.writeTransformAttr(&e.body, matrix)
	e.body.WriteString(`/>`)
	return nil
}

// DrawScene 递归输出嵌套子场景分组
// 入参: sub 子场景, matrix 变换矩阵, opacity 透明度
// 返回: error 导出错误
func (e *encoder) DrawScene(sub *gfxgo.Scene, matrix gfxgo.Matrix, opacity float32) error {
	if sub == nil || sub.Empty() || opacity <= 0 {
		return nil
	}
	e.body.WriteString(`<g`)
	if opacity < 1-1e-4 {
		e.body.WriteString(` opacity="`)
		e.body.WriteString(e.fmtNum(float64(opacity)))
		e.body.WriteByte('"')
	}
	e.writeTransformAttr(&e.body, matrix)
	e.body.WriteByte('>')
	if err := sub.Play(e.ctx, e); err != nil {
		return err
	}
	e.body.WriteString(`</g>`)
	return nil
}

// PushLayer 开启SVG分组以表达矢量裁剪、透明度、混合模式与软蒙版
// 入参: spec 图层配置, matrix 图层矩阵
// 返回: error 导出错误
func (e *encoder) PushLayer(spec gfxgo.LayerSpec, matrix gfxgo.Matrix) error {
	e.layerDepth++
	e.body.WriteString(`<g`)
	if !spec.Clip.Empty() {
		clipID := e.defineClipPath(spec.Clip, spec.ClipRule, matrix)
		if clipID != "" {
			e.body.WriteString(` clip-path="url(#`)
			e.body.WriteString(clipID)
			e.body.WriteString(`)"`)
		}
	}
	if spec.HasOpacity && spec.Opacity < 1-1e-4 {
		e.body.WriteString(` opacity="`)
		e.body.WriteString(e.fmtNum(float64(spec.Opacity)))
		e.body.WriteByte('"')
	}
	if blend := svgBlendName(spec.Blend); blend != "" {
		e.body.WriteString(` style="mix-blend-mode:`)
		e.body.WriteString(blend)
		if spec.Isolated {
			e.body.WriteString(`;isolation:isolate`)
		}
		e.body.WriteByte('"')
	} else if spec.Isolated {
		e.body.WriteString(` style="isolation:isolate"`)
	}
	if spec.Mask != nil {
		maskID, err := e.defineSoftMask(spec.Mask, matrix)
		if err != nil {
			return err
		}
		if maskID != "" {
			e.body.WriteString(` mask="url(#`)
			e.body.WriteString(maskID)
			e.body.WriteString(`)"`)
		}
	}
	e.body.WriteByte('>')
	return nil
}

// PopLayer 关闭当前SVG图层分组
// 返回: error 导出错误
func (e *encoder) PopLayer() error {
	if e.layerDepth <= 0 {
		return nil
	}
	e.layerDepth--
	e.body.WriteString(`</g>`)
	return nil
}

// PushTag 输出带自定义ID与属性的SVG语义分组元素
// 入参: tag 标签信息
// 返回: error 导出错误
func (e *encoder) PushTag(tag gfxgo.Tag) error {
	name := tag.Name
	if name == "" {
		name = "g"
	}
	e.tagStack = append(e.tagStack, name)
	e.body.WriteByte('<')
	e.body.WriteString(name)
	if tag.ID != "" {
		e.body.WriteString(` id="`)
		e.body.WriteString(html.EscapeString(tag.ID))
		e.body.WriteByte('"')
	}
	for _, k := range slices.Sorted(maps.Keys(tag.Attrs)) {
		e.body.WriteByte(' ')
		e.body.WriteString(k)
		e.body.WriteString(`="`)
		e.body.WriteString(html.EscapeString(tag.Attrs[k]))
		e.body.WriteByte('"')
	}
	e.body.WriteByte('>')
	return nil
}

// PopTag 关闭最近开启的语义分组
// 返回: error 导出错误
func (e *encoder) PopTag() error {
	if len(e.tagStack) == 0 {
		return nil
	}
	name := e.tagStack[len(e.tagStack)-1]
	e.tagStack = e.tagStack[:len(e.tagStack)-1]
	e.body.WriteString(`</`)
	e.body.WriteString(name)
	e.body.WriteByte('>')
	return nil
}

// surfaceHref 通过调用方外置钩子或内嵌PNG Data URI返回图像引用地址
// 入参: s 图像表面
// 返回: string href字符串, error 编码错误
func (e *encoder) surfaceHref(s *gfxgo.Surface) (string, error) {
	if e.opts.ImageHref != nil {
		return e.opts.ImageHref(s)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, s.ToImage()); err != nil {
		return "", err
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes()), nil
}

// fmtNum 按配置小数精度格式化浮点数并去除尾部多余零
// 入参: v 浮点数
// 返回: string 紧凑数字字符串
func (e *encoder) fmtNum(v float64) string {
	if math.Abs(v) < 1e-12 || math.IsNaN(v) || math.IsInf(v, 0) {
		return "0"
	}
	s := strconv.FormatFloat(v, 'f', e.prec, 64)
	if strings.ContainsRune(s, '.') {
		s = strings.TrimRight(s, "0")
		s = strings.TrimRight(s, ".")
	}
	if s == "-0" {
		return "0"
	}
	return s
}

// svgBlendName 将BlendMode映射为W3C CSS mix-blend-mode标准名称
// 入参: mode 混合模式
// 返回: string CSS混合模式名称
func svgBlendName(mode gfxgo.BlendMode) string {
	switch mode {
	case gfxgo.BlendMultiply:
		return "multiply"
	case gfxgo.BlendScreen:
		return "screen"
	case gfxgo.BlendOverlay:
		return "overlay"
	case gfxgo.BlendDarken:
		return "darken"
	case gfxgo.BlendLighten:
		return "lighten"
	case gfxgo.BlendColorDodge:
		return "color-dodge"
	case gfxgo.BlendColorBurn:
		return "color-burn"
	case gfxgo.BlendHardLight:
		return "hard-light"
	case gfxgo.BlendSoftLight:
		return "soft-light"
	case gfxgo.BlendDifference:
		return "difference"
	case gfxgo.BlendExclusion:
		return "exclusion"
	case gfxgo.BlendHue:
		return "hue"
	case gfxgo.BlendSaturation:
		return "saturation"
	case gfxgo.BlendColor:
		return "color"
	case gfxgo.BlendLuminosity:
		return "luminosity"
	default:
		return ""
	}
}

// formatHexColor 将非预乘Color编码为#rrggbb十六进制字符串与透明度
// 入参: c 浮点颜色
// 返回: string 十六进制颜色, float32 透明度
func formatHexColor(c gfxgo.Color) (string, float32) {
	n := c.ToNRGBA8()
	return fmt.Sprintf("#%02x%02x%02x", n.R, n.G, n.B), float32(n.A) / 255.0
}
