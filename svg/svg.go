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
	"html"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"

	"github.com/xiaoqidun/gfxgo"
)

// PathMergeMode 定义SVG纯色填充路径合并策略
type PathMergeMode uint8

// 路径合并策略枚举
const (
	PathMergeOff PathMergeMode = iota
	PathMergeAuto
	PathMergeFull
)

// PathMergeOptions 配置SVG纯色填充路径合并策略与自动窗口上限
type PathMergeOptions struct {
	Mode      PathMergeMode
	MaxExtent float64
	MaxOps    int
	MaxBytes  int
}

// EncodeOptions 配置SVG 2矢量导出尺寸、单位、精度、路径合并、元数据与资源外置钩子
type EncodeOptions struct {
	Width     float64
	Height    float64
	Unit      string
	Precision int
	PathMerge PathMergeOptions
	Metadata  string
	ImageHref func(surface *gfxgo.Surface) (string, error)
}

// TextSpan 描述SVG文本元素解析后的位置、排版样式与原始文本内容
type TextSpan struct {
	X          float64
	Y          float64
	Text       string
	FontFamily string
	FontSize   float64
	FontWeight string
	FontStyle  string
	TextAnchor string
}

// FilterDef 描述SVG滤镜定义节点的标识、属性与原始内部XML片段
type FilterDef struct {
	ID     string
	Attrs  map[string]string
	RawXML []byte
}

// ForeignObject 描述SVG外部对象元素的边界、属性与原始内部XML片段
type ForeignObject struct {
	Bounds gfxgo.Rect
	Attrs  map[string]string
	RawXML []byte
}

// DecodeOptions 配置SVG解析与场景构建的物理分辨率、默认视口、继承色与可选扩展回调
type DecodeOptions struct {
	DPI                  float64
	DefaultWidth         float64
	DefaultHeight        float64
	CurrentColor         *gfxgo.Color
	ResolveImage         func(ctx context.Context, href string) (*gfxgo.Surface, error)
	ResolveText          func(ctx context.Context, span TextSpan) (gfxgo.Path, error)
	ResolveFilter        func(ctx context.Context, def FilterDef) (gfxgo.Filter, error)
	ResolveForeignObject func(ctx context.Context, obj ForeignObject) (*gfxgo.Scene, error)
}

// defRegistry 维护文档级defs缓冲与内容去重索引，供嵌套底纹与蒙版共享
type defRegistry struct {
	nextID int
	ids    map[string]string
	buf    bytes.Buffer
}

// encoder 实现gfxgo.Target Interface，单遍构建SVG 2 defs定义区与正文图元流
type encoder struct {
	ctx           context.Context
	opts          EncodeOptions
	prec          int
	merge         PathMergeOptions
	defs          *defRegistry
	body          bytes.Buffer
	layerDepth    int
	tagStack      []string
	hasPending    bool
	pendingFill   string
	pendingData   []byte
	pendingCursor pathCursor
	pendingBox    fixedBox
	pendingOps    int
	numBuf        [64]byte
	pathBuf       []byte
}

// Encode 将不可变gfxgo.Scene序列化为紧凑SVG 2矢量文档
// 入参: ctx 取消Context, scene 源场景, w 输出流, opts 导出选项
// 返回: error 导出或取消错误
func Encode(ctx context.Context, scene *gfxgo.Scene, w io.Writer, opts EncodeOptions) error {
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
		ctx:   ctx,
		opts:  opts,
		prec:  prec,
		merge: opts.PathMerge.normalize(),
		defs:  &defRegistry{ids: make(map[string]string)},
	}
	if scene != nil {
		if err := scene.Play(ctx, enc); err != nil {
			return err
		}
		enc.finishFragment()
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
	if enc.defs.buf.Len() > 0 {
		_, _ = bw.WriteString(`<defs>`)
		_, _ = bw.Write(enc.defs.buf.Bytes())
		_, _ = bw.WriteString(`</defs>`)
	}
	_, _ = bw.Write(enc.body.Bytes())
	_, _ = bw.WriteString(`</svg>`)
	return bw.Flush()
}

// Parse 解析SVG文档流为可复用的不可变Document对象，供多次不同配置构建场景
// 入参: ctx 取消Context, r SVG输入流, opts 解析选项
// 返回: *Document 已解析SVG文档, error 解析或取消错误
func Parse(ctx context.Context, r io.Reader, opts DecodeOptions) (*Document, error) {
	return parseSVGDocument(ctx, r, opts)
}

// Decode 一步完成SVG文档解析并求值生成不可变gfxgo.Scene
// 入参: ctx 取消Context, r SVG输入流, opts 解码选项
// 返回: *gfxgo.Scene 场景对象, error 解析或取消错误
func Decode(ctx context.Context, r io.Reader, opts DecodeOptions) (*gfxgo.Scene, error) {
	doc, err := parseSVGDocument(ctx, r, opts)
	if err != nil {
		return nil, err
	}
	return doc.BuildScene(ctx, opts)
}

// Fill 输出矢量路径填充元素，开启合并模式时自动合并连续同色不透明非零路径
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
	if e.merge.Mode != PathMergeOff && paint.Kind == gfxgo.PaintSolid && rule == gfxgo.FillNonZero && opacity >= 1-1e-4 {
		if scale := quantScale(e.prec); scale > 0 {
			tp := path
			if !matrix.IsZero() && !matrix.IsIdentity() {
				tp = path.Transform(matrix)
			}
			curves := tp.ToCurves(math.Pow(10, -float64(e.prec)) * 0.5)
			if box, ops, ok := inspectCompactPath(curves, float64(scale)); ok {
				if e.merge.Mode == PathMergeFull {
					if e.hasPending && e.pendingFill != fillAttr {
						e.flushPendingFill()
					}
					if !e.hasPending {
						e.hasPending = true
						e.pendingFill = fillAttr
						e.pendingCursor = pathCursor{}
						e.pendingData = e.pendingData[:0]
					}
					e.pendingData = appendCompactPath(e.pendingData, curves, e.prec, scale, &e.pendingCursor)
					e.pendingOps += ops
					return nil
				}
				maxExt := int64(math.Round(e.merge.MaxExtent * float64(scale)))
				if e.hasPending && e.pendingFill == fillAttr {
					uMinX, uMinY := min(e.pendingBox.minX, box.minX), min(e.pendingBox.minY, box.minY)
					uMaxX, uMaxY := max(e.pendingBox.maxX, box.maxX), max(e.pendingBox.maxY, box.maxY)
					if uMaxX-uMinX <= maxExt && uMaxY-uMinY <= maxExt && e.pendingOps+ops <= e.merge.MaxOps && len(e.pendingData) < e.merge.MaxBytes {
						e.pendingBox = fixedBox{minX: uMinX, minY: uMinY, maxX: uMaxX, maxY: uMaxY}
						e.pendingData = appendCompactPath(e.pendingData, curves, e.prec, scale, &e.pendingCursor)
						e.pendingOps += ops
						return nil
					}
				}
				e.flushPendingFill()
				e.hasPending = true
				e.pendingFill = fillAttr
				e.pendingBox = box
				e.pendingOps = ops
				e.pendingCursor = pathCursor{}
				e.pendingData = appendCompactPath(e.pendingData[:0], curves, e.prec, scale, &e.pendingCursor)
				return nil
			}
		}
	}
	e.flushPendingFill()
	d := e.encodePathBytes(path)
	if len(d) == 0 {
		return nil
	}
	e.body.WriteString(`<path d="`)
	e.body.Write(d)
	e.body.WriteString(`" fill="`)
	e.body.WriteString(fillAttr)
	e.body.WriteByte('"')
	if opacity < 1-1e-4 {
		e.body.WriteString(` fill-opacity="`)
		e.writeNum(&e.body, float64(opacity))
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
	if style.Align != gfxgo.AlignCenter || style.StartCap != nil || style.EndCap != nil || style.DashCap != nil || (!style.PenMatrix.IsZero() && !style.PenMatrix.IsIdentity()) {
		if style.Hairline {
			devPath := path.Transform(matrix)
			devStyle := style
			devStyle.Width = max(style.Width, 1)
			devStyle.Hairline = false
			devStyle.PenMatrix = gfxgo.Matrix{}
			outlined, err := gfxgo.StrokePath(devPath, devStyle)
			if err != nil {
				return err
			}
			return e.Fill(outlined, gfxgo.FillNonZero, gfxgo.Identity(), transformPaint(paint, matrix))
		}
		outlined, err := gfxgo.StrokePath(path, style)
		if err != nil {
			return err
		}
		return e.Fill(outlined, gfxgo.FillNonZero, matrix, paint)
	}
	e.flushPendingFill()
	strokeAttr, opacity, err := e.resolvePaint(paint)
	if err != nil || strokeAttr == "" {
		return err
	}
	d := e.encodePathBytes(path)
	if len(d) == 0 {
		return nil
	}
	e.body.WriteString(`<path d="`)
	e.body.Write(d)
	e.body.WriteString(`" fill="none" stroke="`)
	e.body.WriteString(strokeAttr)
	e.body.WriteString(`" stroke-width="`)
	e.writeNum(&e.body, style.Width)
	e.body.WriteByte('"')
	if opacity < 1-1e-4 {
		e.body.WriteString(` stroke-opacity="`)
		e.writeNum(&e.body, float64(opacity))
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
	if style.MiterLimit != nil && *style.MiterLimit > 0 && math.Abs(*style.MiterLimit-4) > 1e-4 {
		e.body.WriteString(` stroke-miterlimit="`)
		e.writeNum(&e.body, *style.MiterLimit)
		e.body.WriteByte('"')
	}
	if len(style.Dashes) > 0 {
		e.body.WriteString(` stroke-dasharray="`)
		for i, v := range style.Dashes {
			if i > 0 {
				e.body.WriteByte(' ')
			}
			e.writeNum(&e.body, v)
		}
		e.body.WriteByte('"')
		if math.Abs(style.DashOffset) > 1e-6 {
			e.body.WriteString(` stroke-dashoffset="`)
			e.writeNum(&e.body, style.DashOffset)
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
	e.flushPendingFill()
	href, err := e.surfaceHref(surface)
	if err != nil || href == "" {
		return err
	}
	e.body.WriteString(`<image x="`)
	e.writeNum(&e.body, dst.Min.X)
	e.body.WriteString(`" y="`)
	e.writeNum(&e.body, dst.Min.Y)
	e.body.WriteString(`" width="`)
	e.writeNum(&e.body, dst.Width())
	e.body.WriteString(`" height="`)
	e.writeNum(&e.body, dst.Height())
	e.body.WriteString(`" preserveAspectRatio="none" href="`)
	e.body.WriteString(html.EscapeString(href))
	e.body.WriteByte('"')
	if filter == gfxgo.FilterNearest {
		e.body.WriteString(` image-rendering="pixelated"`)
	}
	if opacity < 1-1e-4 {
		e.body.WriteString(` opacity="`)
		e.writeNum(&e.body, float64(opacity))
		e.body.WriteByte('"')
	}
	e.writeTransformAttr(&e.body, matrix)
	e.body.WriteString(`/>`)
	return nil
}

// DrawMask 将Alpha掩码转为带SVG mask的染色矩形写出
// 入参: mask 掩码表面, dst 目标区域, matrix 变换矩阵, filter 重采样模式, paint 填充着色器
// 返回: error 导出错误
func (e *encoder) DrawMask(mask *gfxgo.Surface, dst gfxgo.Rect, matrix gfxgo.Matrix, filter gfxgo.FilterMode, paint gfxgo.Paint) error {
	if mask == nil || dst.Empty() {
		return nil
	}
	e.flushPendingFill()
	href, err := e.surfaceHref(mask)
	if err != nil || href == "" {
		return err
	}
	var maskBody bytes.Buffer
	maskBody.WriteString(`" style="mask-type:alpha"><image x="`)
	e.writeNum(&maskBody, dst.Min.X)
	maskBody.WriteString(`" y="`)
	e.writeNum(&maskBody, dst.Min.Y)
	maskBody.WriteString(`" width="`)
	e.writeNum(&maskBody, dst.Width())
	maskBody.WriteString(`" height="`)
	e.writeNum(&maskBody, dst.Height())
	maskBody.WriteString(`" preserveAspectRatio="none" href="`)
	maskBody.WriteString(html.EscapeString(href))
	maskBody.WriteByte('"')
	if filter == gfxgo.FilterNearest {
		maskBody.WriteString(` image-rendering="pixelated"`)
	}
	maskBody.WriteString(`/></mask>`)
	maskID := e.registerDef(`<mask id="`, maskBody.String())
	fillAttr, opacity, err := e.resolvePaint(paint)
	if err != nil || fillAttr == "" {
		return err
	}
	e.body.WriteString(`<rect x="`)
	e.writeNum(&e.body, dst.Min.X)
	e.body.WriteString(`" y="`)
	e.writeNum(&e.body, dst.Min.Y)
	e.body.WriteString(`" width="`)
	e.writeNum(&e.body, dst.Width())
	e.body.WriteString(`" height="`)
	e.writeNum(&e.body, dst.Height())
	e.body.WriteString(`" fill="`)
	e.body.WriteString(fillAttr)
	e.body.WriteString(`" mask="url(#`)
	e.body.WriteString(maskID)
	e.body.WriteString(`)"`)
	if opacity < 1-1e-4 {
		e.body.WriteString(` fill-opacity="`)
		e.writeNum(&e.body, float64(opacity))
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
	e.flushPendingFill()
	e.body.WriteString(`<g`)
	if opacity < 1-1e-4 {
		e.body.WriteString(` opacity="`)
		e.writeNum(&e.body, float64(opacity))
		e.body.WriteByte('"')
	}
	e.writeTransformAttr(&e.body, matrix)
	e.body.WriteByte('>')
	if err := sub.Play(e.ctx, e); err != nil {
		return err
	}
	e.flushPendingFill()
	e.body.WriteString(`</g>`)
	return nil
}

// PushLayer 开启SVG分组以表达矢量裁剪、透明度、混合模式与软蒙版
// 入参: spec 图层配置, matrix 图层矩阵
// 返回: error 导出错误
func (e *encoder) PushLayer(spec gfxgo.LayerSpec, matrix gfxgo.Matrix) error {
	e.flushPendingFill()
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
	if spec.Opacity != nil && *spec.Opacity < 1-1e-4 {
		e.body.WriteString(` opacity="`)
		e.writeNum(&e.body, float64(*spec.Opacity))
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
	e.flushPendingFill()
	e.layerDepth--
	e.body.WriteString(`</g>`)
	return nil
}

// PushTag 输出带自定义ID与属性的SVG语义分组元素
// 入参: tag 标签信息
// 返回: error 导出错误
func (e *encoder) PushTag(tag gfxgo.Tag) error {
	e.flushPendingFill()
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
	e.flushPendingFill()
	name := e.tagStack[len(e.tagStack)-1]
	e.tagStack = e.tagStack[:len(e.tagStack)-1]
	e.body.WriteString(`</`)
	e.body.WriteString(name)
	e.body.WriteByte('>')
	return nil
}

// normalize 归整合并选项并补齐自动模式默认阈值
// 返回: PathMergeOptions 归整后的配置
func (o PathMergeOptions) normalize() PathMergeOptions {
	if o.Mode != PathMergeAuto {
		return PathMergeOptions{Mode: o.Mode}
	}
	out := PathMergeOptions{
		Mode:      PathMergeAuto,
		MaxExtent: o.MaxExtent,
		MaxOps:    o.MaxOps,
		MaxBytes:  o.MaxBytes,
	}
	if out.MaxExtent <= 0 {
		out.MaxExtent = 16
	}
	if out.MaxOps <= 0 {
		out.MaxOps = 160
	}
	if out.MaxBytes <= 0 {
		out.MaxBytes = 2048
	}
	return out
}

// subEncoder 创建共享文档级defs注册表的子编码器
// 返回: *encoder 子编码器
func (e *encoder) subEncoder() *encoder {
	return &encoder{
		ctx:   e.ctx,
		opts:  e.opts,
		prec:  e.prec,
		merge: e.merge,
		defs:  e.defs,
	}
}

// registerDef 按模板内容去重注册defs元素，已存在时直接复用既有ID
// 入参: prefix 含id属性开头的标签前缀, suffix id引号之后至闭合标签的完整模板
// 返回: string 定义ID
func (e *encoder) registerDef(prefix, suffix string) string {
	key := prefix + "\x00" + suffix
	if id, ok := e.defs.ids[key]; ok {
		return id
	}
	e.defs.nextID++
	id := "d" + strconv.Itoa(e.defs.nextID)
	e.defs.ids[key] = id
	e.defs.buf.WriteString(prefix)
	e.defs.buf.WriteString(id)
	e.defs.buf.WriteString(suffix)
	return id
}

// finishFragment 刷出待合并路径并闭合全部未关闭图层与语义标签
func (e *encoder) finishFragment() {
	e.flushPendingFill()
	for e.layerDepth > 0 {
		_ = e.PopLayer()
	}
	for len(e.tagStack) > 0 {
		_ = e.PopTag()
	}
}

// flushPendingFill 将已缓存的待合并纯色填充路径写入正文缓冲
func (e *encoder) flushPendingFill() {
	if !e.hasPending {
		return
	}
	e.body.WriteString(`<path d="`)
	e.body.Write(e.pendingData)
	e.body.WriteString(`" fill="`)
	e.body.WriteString(e.pendingFill)
	e.body.WriteString(`"/>`)
	e.hasPending = false
	e.pendingFill = ""
	e.pendingData = e.pendingData[:0]
	e.pendingCursor = pathCursor{}
	e.pendingOps = 0
}

// surfaceHref 通过调用方外置钩子或内嵌PNG Data URI返回图像引用地址
// 入参: s 图像表面
// 返回: string href字符串, error 编码错误
func (e *encoder) surfaceHref(s *gfxgo.Surface) (string, error) {
	if e.opts.ImageHref != nil {
		return e.opts.ImageHref(s)
	}
	img := s.ToImage()
	if img == nil {
		return "", nil
	}
	var buf bytes.Buffer
	if err := gfxgo.EncodePNG(&buf, img, gfxgo.PNGEncodeOptions{}); err != nil {
		return "", err
	}
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes()), nil
}

// formatNumBytes 使用复用栈缓冲按配置精度格式化紧凑浮点数切片，零字符串分配
// 入参: v 浮点数
// 返回: []byte 紧凑数字字节切片
func (e *encoder) formatNumBytes(v float64) []byte {
	if math.Abs(v) < 1e-12 || v-v != 0 {
		e.numBuf[0] = '0'
		return e.numBuf[:1]
	}
	buf := strconv.AppendFloat(e.numBuf[:0], v, 'f', e.prec, 64)
	dot := -1
	for i, c := range buf {
		if c == '.' {
			dot = i
			break
		}
	}
	if dot >= 0 {
		end := len(buf)
		for end > dot && buf[end-1] == '0' {
			end--
		}
		if end == dot+1 {
			end = dot
		}
		buf = buf[:end]
	}
	if len(buf) == 2 && buf[0] == '-' && buf[1] == '0' {
		e.numBuf[0] = '0'
		return e.numBuf[:1]
	}
	return buf
}

// writeNum 零分配将紧凑浮点数写入目标缓冲
// 入参: buf 目标缓冲, v 浮点数
func (e *encoder) writeNum(buf *bytes.Buffer, v float64) {
	buf.Write(e.formatNumBytes(v))
}

// fmtNum 按配置小数精度格式化浮点数并去除尾部多余零
// 入参: v 浮点数
// 返回: string 紧凑数字字符串
func (e *encoder) fmtNum(v float64) string {
	return string(e.formatNumBytes(v))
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
