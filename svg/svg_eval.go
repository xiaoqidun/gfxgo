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
	"cmp"
	"context"
	"encoding/base64"
	"image"
	_ "image/gif"
	"maps"
	"math"
	"net/url"
	"slices"
	"strings"

	"github.com/xiaoqidun/gfxgo"
)

// computedStyle 保存SVG元素求值时的继承与非继承完整样式状态
type computedStyle struct {
	fill             string
	fillOpacity      float32
	fillRule         gfxgo.FillRule
	stroke           string
	strokeWidth      string
	strokeOpacity    float32
	strokeCap        gfxgo.LineCap
	strokeJoin       gfxgo.LineJoin
	strokeMiterLimit float64
	strokeDashArray  string
	strokeDashOffset string
	vectorEffect     string
	paintOrder       string
	color            gfxgo.Color
	visibility       string
	clipRule         gfxgo.FillRule
	imageRendering   string
	fontFamily       string
	fontSize         float64
	fontWeight       string
	fontStyle        string
	textAnchor       string
	opacity          float32
	display          string
	mixBlendMode     gfxgo.BlendMode
	isolated         bool
	clipPath         string
	mask             string
	maskType         string
	filter           string
}

// matchedRule 记录命中的CSS规则及其最高匹配特异性用于按标准排序
type matchedRule struct {
	spec  int
	order int
	decls map[string]string
}

// evaluator 负责将只读Document树按SVG 2语义求值为不可变gfxgo.Scene
type evaluator struct {
	ctx        context.Context
	doc        *Document
	opts       DecodeOptions
	dpi        float64
	activeIDs  map[string]bool
	chain      []*svgNode
	matchedBuf []matchedRule
	ruleStamp  []uint32
	rulePos    []int32
	matchStamp uint32
	steps      int
}

// BuildScene 根据已解析的Document树按解码选项构建不可变gfxgo.Scene
// 入参: ctx 取消Context, opts 解码与扩展回调选项
// 返回: *gfxgo.Scene 场景对象, error 求值或取消错误
func (d *Document) BuildScene(ctx context.Context, opts DecodeOptions) (*gfxgo.Scene, error) {
	if d == nil || d.root == nil {
		return nil, gfxgo.ErrInvalid
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dpi := opts.DPI
	if dpi <= 0 {
		dpi = d.dpi
	}
	if dpi <= 0 {
		dpi = 96
	}
	curColor := gfxgo.Black
	if opts.CurrentColor != nil {
		curColor = *opts.CurrentColor
	}
	ev := &evaluator{
		ctx:       ctx,
		doc:       d,
		opts:      opts,
		dpi:       dpi,
		activeIDs: make(map[string]bool),
		chain:     make([]*svgNode, 1, 16),
	}
	ev.chain[0] = d.root
	rec := gfxgo.NewRecorder()
	base := defaultStyle(curColor)
	rootStyle := ev.resolveStyle(d.root, base, ev.chain)
	if strings.EqualFold(rootStyle.display, "none") {
		return rec.Finish(), nil
	}
	vpW, vpH := d.width, d.height
	if d.hasViewBox {
		vpW, vpH = d.viewBox.Width(), d.viewBox.Height()
	}
	hasRootTransform := false
	if d.hasViewBox && d.width > 0 && d.height > 0 {
		m := computeViewBoxMatrix(d.viewBox, gfxgo.RectXYWH(0, 0, d.width, d.height), d.preserveAspectRatio)
		if !m.IsIdentity() {
			rec.Save()
			rec.Concat(m)
			hasRootTransform = true
		}
	}
	for _, child := range d.root.children {
		if err := ev.evalNode(rec, child, rootStyle, vpW, vpH); err != nil {
			return nil, err
		}
	}
	if hasRootTransform {
		rec.Restore()
	}
	return rec.Finish(), nil
}

// defaultStyle 返回符合W3C SVG 2规范的初始样式状态
// 入参: curColor 根currentColor
// 返回: computedStyle 初始样式
func defaultStyle(curColor gfxgo.Color) computedStyle {
	return computedStyle{
		fill:             "#000",
		fillOpacity:      1,
		fillRule:         gfxgo.FillNonZero,
		stroke:           "none",
		strokeWidth:      "1",
		strokeOpacity:    1,
		strokeCap:        gfxgo.CapButt,
		strokeJoin:       gfxgo.JoinMiter,
		strokeMiterLimit: 4,
		color:            curColor,
		visibility:       "visible",
		clipRule:         gfxgo.FillNonZero,
		fontSize:         16,
		textAnchor:       "start",
		opacity:          1,
	}
}

// inheritStyle 从父样式复制可继承属性并重置非继承元素级属性
// 入参: parent 父样式
// 返回: computedStyle 子元素初始样式
func inheritStyle(parent computedStyle) computedStyle {
	st := parent
	st.opacity = 1
	st.display = ""
	st.mixBlendMode = gfxgo.BlendNormal
	st.isolated = false
	st.clipPath = ""
	st.mask = ""
	st.maskType = ""
	st.filter = ""
	return st
}

// matchCSSRules 通过规则桶索引O(1)检索匹配当前节点的CSS规则并按特异性与声明序排序
// 入参: node 目标节点, chain 从根到当前节点的祖先路径
// 返回: []matchedRule 复用缓冲中按优先级排序的命中规则切片
func (e *evaluator) matchCSSRules(node *svgNode, chain []*svgNode) []matchedRule {
	rules := e.doc.rules
	if len(rules) == 0 {
		return nil
	}
	if len(e.ruleStamp) < len(rules) {
		e.ruleStamp = make([]uint32, len(rules))
		e.rulePos = make([]int32, len(rules))
	}
	e.matchStamp++
	if e.matchStamp == 0 {
		clear(e.ruleStamp)
		e.matchStamp = 1
	}
	stamp := e.matchStamp
	matched := e.matchedBuf[:0]
	ruleStamp := e.ruleStamp
	rulePos := e.rulePos
	visit := func(bucket []cssIndexedSelector) {
		for _, cand := range bucket {
			ri := cand.ruleIdx
			if ruleStamp[ri] == stamp && matched[rulePos[ri]].spec >= cand.sel.spec {
				continue
			}
			if !matchCSSSelector(cand.sel, chain) {
				continue
			}
			if ruleStamp[ri] == stamp {
				matched[rulePos[ri]].spec = cand.sel.spec
				continue
			}
			ruleStamp[ri] = stamp
			rulePos[ri] = int32(len(matched))
			r := rules[ri]
			matched = append(matched, matchedRule{spec: cand.sel.spec, order: r.order, decls: r.decls})
		}
	}
	idx := &e.doc.ruleIndex
	if node.id != "" && len(idx.byID) > 0 {
		if b := idx.byID[node.id]; len(b) > 0 {
			visit(b)
		}
	}
	if len(node.classes) > 0 && len(idx.byClass) > 0 {
		for _, cls := range node.classes {
			if b := idx.byClass[cls]; len(b) > 0 {
				visit(b)
			}
		}
	}
	if len(idx.byTag) > 0 {
		if b := idx.byTag[node.tag]; len(b) > 0 {
			visit(b)
		}
	}
	if len(idx.universal) > 0 {
		visit(idx.universal)
	}
	e.matchedBuf = matched
	if len(matched) > 1 {
		slices.SortFunc(matched, func(a, b matchedRule) int {
			if c := cmp.Compare(a.spec, b.spec); c != 0 {
				return c
			}
			return cmp.Compare(a.order, b.order)
		})
	}
	return matched
}

// resolveStyle 按表现属性、匹配<style>规则（按特异性与顺序）与内联style优先级合并节点样式
// 入参: node 目标节点, parent 父样式, chain 从根到当前节点的祖先路径
// 返回: computedStyle 最终计算样式
func (e *evaluator) resolveStyle(node *svgNode, parent computedStyle, chain []*svgNode) computedStyle {
	st := inheritStyle(parent)
	for k, v := range node.attrs {
		applyStyleProp(&st, k, v, parent, e.dpi)
	}
	if len(e.doc.rules) > 0 {
		for _, mr := range e.matchCSSRules(node, chain) {
			for k, v := range mr.decls {
				applyStyleProp(&st, k, v, parent, e.dpi)
			}
		}
	}
	for k, v := range node.inline {
		applyStyleProp(&st, k, v, parent, e.dpi)
	}
	return st
}

// applyStyleProp 将单条样式或表现属性应用至计算样式结构体
// 入参: st 目标样式指针, k 小写属性名, v 属性值, parent 父样式, dpi 分辨率
func applyStyleProp(st *computedStyle, k, v string, parent computedStyle, dpi float64) {
	val := strings.TrimSpace(v)
	if val == "" || strings.EqualFold(val, "inherit") {
		return
	}
	switch k {
	case "color":
		if c, ok := parseColor(val, parent.color); ok {
			st.color = c
		}
	case "fill":
		st.fill = val
	case "fill-opacity":
		if op, ok := parseOpacity(val); ok {
			st.fillOpacity = op
		}
	case "fill-rule":
		if strings.EqualFold(val, "evenodd") {
			st.fillRule = gfxgo.FillEvenOdd
		} else if strings.EqualFold(val, "nonzero") {
			st.fillRule = gfxgo.FillNonZero
		}
	case "clip-rule":
		if strings.EqualFold(val, "evenodd") {
			st.clipRule = gfxgo.FillEvenOdd
		} else if strings.EqualFold(val, "nonzero") {
			st.clipRule = gfxgo.FillNonZero
		}
	case "stroke":
		st.stroke = val
	case "stroke-width":
		st.strokeWidth = val
	case "stroke-opacity":
		if op, ok := parseOpacity(val); ok {
			st.strokeOpacity = op
		}
	case "stroke-linecap":
		switch strings.ToLower(val) {
		case "round":
			st.strokeCap = gfxgo.CapRound
		case "square":
			st.strokeCap = gfxgo.CapSquare
		case "butt":
			st.strokeCap = gfxgo.CapButt
		}
	case "stroke-linejoin":
		switch strings.ToLower(val) {
		case "round":
			st.strokeJoin = gfxgo.JoinRound
		case "bevel":
			st.strokeJoin = gfxgo.JoinBevel
		case "miter-clip":
			st.strokeJoin = gfxgo.JoinMiterClip
		case "arcs":
			st.strokeJoin = gfxgo.JoinArcs
		case "miter":
			st.strokeJoin = gfxgo.JoinMiter
		}
	case "stroke-miterlimit":
		if nums := parseNumberList(val); len(nums) > 0 && nums[0] > 0 {
			st.strokeMiterLimit = nums[0]
		}
	case "stroke-dasharray":
		st.strokeDashArray = val
	case "stroke-dashoffset":
		st.strokeDashOffset = val
	case "vector-effect":
		st.vectorEffect = strings.ToLower(val)
	case "paint-order":
		st.paintOrder = strings.ToLower(val)
	case "opacity":
		if op, ok := parseOpacity(val); ok {
			st.opacity = op
		}
	case "display":
		st.display = strings.ToLower(val)
	case "visibility":
		st.visibility = strings.ToLower(val)
	case "mix-blend-mode":
		st.mixBlendMode = parseBlendMode(val)
	case "isolation":
		st.isolated = strings.EqualFold(val, "isolate")
	case "clip-path":
		if id, _, ok := extractURLRef(val); ok {
			st.clipPath = id
		} else if strings.EqualFold(val, "none") {
			st.clipPath = ""
		}
	case "mask":
		if id, _, ok := extractURLRef(val); ok {
			st.mask = id
		} else if strings.EqualFold(val, "none") {
			st.mask = ""
		}
	case "mask-type":
		st.maskType = strings.ToLower(val)
	case "filter":
		if id, _, ok := extractURLRef(val); ok {
			st.filter = id
		} else if strings.EqualFold(val, "none") {
			st.filter = ""
		}
	case "image-rendering":
		st.imageRendering = strings.ToLower(val)
	case "font-family":
		st.fontFamily = val
	case "font-size":
		if sz, ok := parseLength(val, parent.fontSize, parent.fontSize, dpi); ok && sz > 0 {
			st.fontSize = sz
		}
	case "font-weight":
		st.fontWeight = val
	case "font-style":
		st.fontStyle = val
	case "text-anchor":
		st.textAnchor = strings.ToLower(val)
	}
}

// evalNode 求值单个SVG元素，处理变换、图层裁剪蒙版混合及各类图元绘制
// 入参: rec 场景录制器, node 当前节点, parent 父样式, vpW 当前视口宽, vpH 当前视口高
// 返回: error 求值或取消错误
func (e *evaluator) evalNode(rec *gfxgo.Recorder, node *svgNode, parent computedStyle, vpW, vpH float64) error {
	e.steps++
	if e.steps&127 == 0 {
		if err := e.ctx.Err(); err != nil {
			return err
		}
	}
	switch node.tag {
	case "defs", "symbol", "style", "title", "desc", "metadata", "script",
		"lineargradient", "radialgradient", "pattern", "clippath", "mask", "filter":
		return nil
	}
	prevChainLen := len(e.chain)
	e.chain = append(e.chain, node)
	err := e.evalNodeInChain(rec, node, parent, vpW, vpH)
	e.chain = e.chain[:prevChainLen]
	return err
}

// evalNodeInChain 在已入栈的祖先链上下文中求值单个SVG元素及其子树
// 入参: rec 场景录制器, node 当前节点, parent 父样式, vpW 当前视口宽, vpH 当前视口高
// 返回: error 求值或取消错误
func (e *evaluator) evalNodeInChain(rec *gfxgo.Recorder, node *svgNode, parent computedStyle, vpW, vpH float64) error {
	st := e.resolveStyle(node, parent, e.chain)
	if st.display == "none" || st.opacity <= 0 {
		return nil
	}
	hasTransform := false
	if tr := strings.TrimSpace(node.attrs["transform"]); tr != "" {
		if m := parseTransform(tr); !m.IsIdentity() {
			rec.Save()
			rec.Concat(m)
			hasTransform = true
		}
	}
	shapePath, isShape := e.buildShapePath(node, st.fontSize, vpW, vpH)
	var elemBBox gfxgo.Rect
	if isShape {
		elemBBox = shapePath.Bounds()
	} else if node.tag == "image" || node.tag == "foreignobject" {
		elemBBox = e.nodeBoxRect(node, st.fontSize, vpW, vpH)
	}
	var layerSpec gfxgo.LayerSpec
	needLayer := false
	if st.opacity < 1-1e-4 {
		layerSpec.Opacity = new(st.opacity)
		layerSpec.Isolated = true
		needLayer = true
	}
	if st.mixBlendMode != gfxgo.BlendNormal {
		layerSpec.Blend = st.mixBlendMode
		needLayer = true
	}
	if st.isolated {
		layerSpec.Isolated = true
		needLayer = true
	}
	if st.clipPath != "" {
		if clipP, clipRule, ok := e.resolveClipPath(st.clipPath, elemBBox, vpW, vpH); ok && !clipP.Empty() {
			layerSpec.Clip = clipP
			layerSpec.ClipRule = clipRule
			needLayer = true
		}
	}
	if st.mask != "" {
		sm, err := e.resolveSoftMask(st.mask, elemBBox, vpW, vpH)
		if err != nil {
			if hasTransform {
				rec.Restore()
			}
			return err
		}
		if sm != nil {
			layerSpec.Mask = sm
			needLayer = true
		}
	}
	if st.filter != "" && e.opts.ResolveFilter != nil {
		if fNode := e.doc.defs[st.filter]; fNode != nil && fNode.tag == "filter" {
			flt, err := e.opts.ResolveFilter(e.ctx, FilterDef{ID: fNode.id, Attrs: maps.Clone(fNode.attrs), RawXML: bytes.Clone(fNode.rawXML)})
			if err != nil {
				if hasTransform {
					rec.Restore()
				}
				return err
			}
			if flt != nil {
				layerSpec.Filter = flt
				needLayer = true
			}
		}
	}
	if needLayer {
		rec.PushLayer(layerSpec)
	}
	visible := st.visibility != "hidden" && st.visibility != "collapse"
	var evalErr error
	switch {
	case isShape:
		if visible && !shapePath.Empty() {
			evalErr = e.drawShape(rec, shapePath, st, vpW, vpH)
		}
	case node.tag == "g" || node.tag == "a":
		for _, child := range node.children {
			if evalErr = e.evalNode(rec, child, st, vpW, vpH); evalErr != nil {
				break
			}
		}
	case node.tag == "svg":
		evalErr = e.evalNestedSVG(rec, node, st, vpW, vpH)
	case node.tag == "use":
		evalErr = e.evalUse(rec, node, st, vpW, vpH)
	case node.tag == "image":
		if visible {
			evalErr = e.evalImage(rec, node, st, vpW, vpH)
		}
	case node.tag == "text":
		if visible {
			evalErr = e.evalText(rec, node, st, vpW, vpH)
		}
	case node.tag == "foreignobject":
		if visible {
			evalErr = e.evalForeignObject(rec, node, st.fontSize, vpW, vpH)
		}
	}
	if needLayer {
		rec.PopLayer()
	}
	if hasTransform {
		rec.Restore()
	}
	return evalErr
}

// evalNestedSVG 求值嵌套<svg>元素的局部坐标定位、视口裁剪与viewBox缩放
// 入参: rec 场景录制器, node 嵌套svg节点, st 当前样式, vpW 父视口宽, vpH 父视口高
// 返回: error 求值或取消错误
func (e *evaluator) evalNestedSVG(rec *gfxgo.Recorder, node *svgNode, st computedStyle, vpW, vpH float64) error {
	x, _ := parseLength(node.attrs["x"], vpW, st.fontSize, e.dpi)
	y, _ := parseLength(node.attrs["y"], vpH, st.fontSize, e.dpi)
	w, okW := parseLength(node.attrs["width"], vpW, st.fontSize, e.dpi)
	h, okH := parseLength(node.attrs["height"], vpH, st.fontSize, e.dpi)
	if !okW {
		w = vpW
	}
	if !okH {
		h = vpH
	}
	if w <= 0 || h <= 0 {
		return nil
	}
	var clipB gfxgo.PathBuilder
	clipB.AddRect(gfxgo.RectXYWH(x, y, w, h))
	rec.PushLayer(gfxgo.LayerSpec{Clip: clipB.Build(), ClipRule: gfxgo.FillNonZero})
	rec.Save()
	childW, childH := w, h
	if vb, ok := parseViewBox(node.attrs["viewbox"]); ok {
		rec.Concat(computeViewBoxMatrix(vb, gfxgo.RectXYWH(x, y, w, h), node.attrs["preserveaspectratio"]))
		childW, childH = vb.Width(), vb.Height()
	} else if x != 0 || y != 0 {
		rec.Concat(gfxgo.Translate(x, y))
	}
	var err error
	for _, child := range node.children {
		if err = e.evalNode(rec, child, st, childW, childH); err != nil {
			break
		}
	}
	rec.Restore()
	rec.PopLayer()
	return err
}

// evalUse 求值<use>复用元素，支持<symbol>/<svg>视口适配并自动打断循环引用
// 入参: rec 场景录制器, node use节点, st 当前样式, vpW 视口宽, vpH 视口高
// 返回: error 求值或取消错误
func (e *evaluator) evalUse(rec *gfxgo.Recorder, node *svgNode, st computedStyle, vpW, vpH float64) error {
	ref := strings.TrimPrefix(strings.TrimSpace(node.attrs["href"]), "#")
	if ref == "" || e.activeIDs[ref] {
		return nil
	}
	target := e.doc.defs[ref]
	if target == nil {
		return nil
	}
	e.activeIDs[ref] = true
	defer delete(e.activeIDs, ref)
	x, _ := parseLength(node.attrs["x"], vpW, st.fontSize, e.dpi)
	y, _ := parseLength(node.attrs["y"], vpH, st.fontSize, e.dpi)
	rec.Save()
	if x != 0 || y != 0 {
		rec.Concat(gfxgo.Translate(x, y))
	}
	var err error
	if target.tag == "symbol" || target.tag == "svg" {
		w, okW := parseLength(node.attrs["width"], vpW, st.fontSize, e.dpi)
		h, okH := parseLength(node.attrs["height"], vpH, st.fontSize, e.dpi)
		if !okW {
			w, okW = parseLength(target.attrs["width"], vpW, st.fontSize, e.dpi)
		}
		if !okH {
			h, okH = parseLength(target.attrs["height"], vpH, st.fontSize, e.dpi)
		}
		vb, hasVB := parseViewBox(target.attrs["viewbox"])
		if !okW {
			if hasVB {
				w = vb.Width()
			} else {
				w = vpW
			}
		}
		if !okH {
			if hasVB {
				h = vb.Height()
			} else {
				h = vpH
			}
		}
		childW, childH := w, h
		if hasVB && w > 0 && h > 0 {
			rec.Concat(computeViewBoxMatrix(vb, gfxgo.RectXYWH(0, 0, w, h), target.attrs["preserveaspectratio"]))
			childW, childH = vb.Width(), vb.Height()
		}
		prevLen := len(e.chain)
		e.chain = append(e.chain, target)
		targetStyle := e.resolveStyle(target, st, e.chain)
		for _, child := range target.children {
			if err = e.evalNode(rec, child, targetStyle, childW, childH); err != nil {
				break
			}
		}
		e.chain = e.chain[:prevLen]
	} else {
		err = e.evalNode(rec, target, st, vpW, vpH)
	}
	rec.Restore()
	return err
}

// evalImage 解码内联data URI图像或通过ResolveImage回调加载图像并按preserveAspectRatio绘制
// 入参: rec 场景录制器, node image节点, st 当前样式, vpW 视口宽, vpH 视口高
// 返回: error 加载或取消错误
func (e *evaluator) evalImage(rec *gfxgo.Recorder, node *svgNode, st computedStyle, vpW, vpH float64) error {
	href := strings.TrimSpace(node.attrs["href"])
	if href == "" {
		return nil
	}
	box := e.nodeBoxRect(node, st.fontSize, vpW, vpH)
	if box.Empty() {
		return nil
	}
	surf, err := e.loadImageSurface(href)
	if err != nil || surf == nil || surf.Width <= 0 || surf.Height <= 0 {
		return err
	}
	filter := gfxgo.FilterAuto
	if strings.Contains(st.imageRendering, "pixelated") || strings.Contains(st.imageRendering, "crisp-edges") {
		filter = gfxgo.FilterNearest
	}
	par := strings.TrimSpace(node.attrs["preserveaspectratio"])
	if par == "" {
		par = "xMidYMid meet"
	}
	srcRect := gfxgo.RectXYWH(0, 0, float64(surf.Width), float64(surf.Height))
	m := computeViewBoxMatrix(srcRect, box, par)
	needClip := strings.Contains(par, "slice")
	if needClip {
		var cb gfxgo.PathBuilder
		cb.AddRect(box)
		rec.PushLayer(gfxgo.LayerSpec{Clip: cb.Build(), ClipRule: gfxgo.FillNonZero})
	}
	rec.Save()
	rec.Concat(m)
	rec.DrawImage(surf, srcRect, filter, 1)
	rec.Restore()
	if needClip {
		rec.PopLayer()
	}
	return nil
}

// loadImageSurface 优先解码内联data URI图像，其他引用交由ResolveImage回调解析
// 入参: href 图像引用地址
// 返回: *gfxgo.Surface 图像表面, error 解码或回调错误
func (e *evaluator) loadImageSurface(href string) (*gfxgo.Surface, error) {
	if strings.HasPrefix(strings.ToLower(href), "data:") {
		comma := strings.IndexByte(href, ',')
		if comma < 0 {
			return nil, nil
		}
		meta := strings.ToLower(href[5:comma])
		payload := href[comma+1:]
		var data []byte
		if strings.Contains(meta, ";base64") {
			cleaned := strings.Map(func(r rune) rune {
				if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
					return -1
				}
				return r
			}, payload)
			decoded, err := base64.StdEncoding.DecodeString(cleaned)
			if err != nil {
				decoded, err = base64.RawStdEncoding.DecodeString(cleaned)
				if err != nil {
					return nil, nil
				}
			}
			data = decoded
		} else {
			unescaped, err := url.QueryUnescape(payload)
			if err != nil {
				return nil, nil
			}
			data = []byte(unescaped)
		}
		if len(data) >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G' && data[4] == 0x0d && data[5] == 0x0a && data[6] == 0x1a && data[7] == 0x0a {
			surf, err := gfxgo.DecodePNGToSurfaceContext(e.ctx, data)
			if err != nil {
				return nil, nil
			}
			return surf, nil
		}
		if len(data) >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF {
			surf, err := gfxgo.DecodeJPEGToSurfaceContext(e.ctx, data, gfxgo.JPEGDecodeOptions{})
			if err != nil {
				return nil, nil
			}
			return surf, nil
		}
		img, _, err := image.Decode(bytes.NewReader(data))
		if err != nil {
			return nil, nil
		}
		return gfxgo.SurfaceFromImage(img, gfxgo.SRGB())
	}
	if e.opts.ResolveImage != nil {
		return e.opts.ResolveImage(e.ctx, href)
	}
	return nil, nil
}

// evalText 收集文本内容并通过可选ResolveText回调获取轮廓路径后按正常画刷样式绘制
// 入参: rec 场景录制器, node text节点, st 当前样式, vpW 视口宽, vpH 视口高
// 返回: error 回调或绘制错误
func (e *evaluator) evalText(rec *gfxgo.Recorder, node *svgNode, st computedStyle, vpW, vpH float64) error {
	if e.opts.ResolveText == nil {
		return nil
	}
	x, _ := parseLength(node.attrs["x"], vpW, st.fontSize, e.dpi)
	y, _ := parseLength(node.attrs["y"], vpH, st.fontSize, e.dpi)
	var sb strings.Builder
	collectNodeText(&sb, node)
	if sb.Len() == 0 {
		return nil
	}
	span := TextSpan{
		X:          x,
		Y:          y,
		Text:       sb.String(),
		FontFamily: st.fontFamily,
		FontSize:   st.fontSize,
		FontWeight: st.fontWeight,
		FontStyle:  st.fontStyle,
		TextAnchor: st.textAnchor,
	}
	p, err := e.opts.ResolveText(e.ctx, span)
	if err != nil || p.Empty() {
		return err
	}
	return e.drawShape(rec, p, st, vpW, vpH)
}

// collectNodeText 递归拼接<text>及子<tspan>中的字符文本
// 入参: sb 字符串构建器, node 当前节点
func collectNodeText(sb *strings.Builder, node *svgNode) {
	sb.WriteString(node.text)
	for _, ch := range node.children {
		if ch.tag == "tspan" {
			collectNodeText(sb, ch)
		}
	}
}

// evalForeignObject 通过可选ResolveForeignObject回调渲染外部嵌入对象子场景
// 入参: rec 场景录制器, node foreignObject节点, fontSize 当前字号, vpW 视口宽, vpH 视口高
// 返回: error 回调错误
func (e *evaluator) evalForeignObject(rec *gfxgo.Recorder, node *svgNode, fontSize, vpW, vpH float64) error {
	if e.opts.ResolveForeignObject == nil {
		return nil
	}
	box := e.nodeBoxRect(node, fontSize, vpW, vpH)
	if box.Empty() {
		return nil
	}
	sub, err := e.opts.ResolveForeignObject(e.ctx, ForeignObject{
		Bounds: box,
		Attrs:  maps.Clone(node.attrs),
		RawXML: bytes.Clone(node.rawXML),
	})
	if err != nil || sub == nil || sub.Empty() {
		return err
	}
	var cb gfxgo.PathBuilder
	cb.AddRect(box)
	rec.PushLayer(gfxgo.LayerSpec{Clip: cb.Build(), ClipRule: gfxgo.FillNonZero})
	rec.DrawScene(sub, gfxgo.Translate(box.Min.X, box.Min.Y), 1)
	rec.PopLayer()
	return nil
}

// nodeBoxRect 解析元素x/y/width/height定位矩形
// 入参: node 目标节点, fontSize 当前字号, vpW 视口宽, vpH 视口高
// 返回: gfxgo.Rect 元素边界矩形
func (e *evaluator) nodeBoxRect(node *svgNode, fontSize, vpW, vpH float64) gfxgo.Rect {
	x, _ := parseLength(node.attrs["x"], vpW, fontSize, e.dpi)
	y, _ := parseLength(node.attrs["y"], vpH, fontSize, e.dpi)
	w, _ := parseLength(node.attrs["width"], vpW, fontSize, e.dpi)
	h, _ := parseLength(node.attrs["height"], vpH, fontSize, e.dpi)
	if w <= 0 || h <= 0 {
		return gfxgo.Rect{}
	}
	return gfxgo.RectXYWH(x, y, w, h)
}

// buildShapePath 将SVG基本几何图元转换为不可变gfxgo.Path
// 入参: node 元素节点, fontSize 当前字号, vpW 视口宽, vpH 视口高
// 返回: gfxgo.Path 几何路径, bool 是否为矢量几何图元
func (e *evaluator) buildShapePath(node *svgNode, fontSize, vpW, vpH float64) (gfxgo.Path, bool) {
	switch node.tag {
	case "path":
		p, err := gfxgo.ParseSVGPath(node.attrs["d"])
		if err != nil {
			return gfxgo.Path{}, true
		}
		return p, true
	case "rect":
		x, _ := parseLength(node.attrs["x"], vpW, fontSize, e.dpi)
		y, _ := parseLength(node.attrs["y"], vpH, fontSize, e.dpi)
		w, _ := parseLength(node.attrs["width"], vpW, fontSize, e.dpi)
		h, _ := parseLength(node.attrs["height"], vpH, fontSize, e.dpi)
		if w <= 0 || h <= 0 {
			return gfxgo.Path{}, true
		}
		rx, hasRX := parseLength(node.attrs["rx"], vpW, fontSize, e.dpi)
		ry, hasRY := parseLength(node.attrs["ry"], vpH, fontSize, e.dpi)
		if hasRX && !hasRY {
			ry = rx
		} else if hasRY && !hasRX {
			rx = ry
		}
		var b gfxgo.PathBuilder
		if rx > 0 && ry > 0 {
			b.AddRoundRect(gfxgo.RectXYWH(x, y, w, h), min(rx, w*0.5), min(ry, h*0.5))
		} else {
			b.AddRect(gfxgo.RectXYWH(x, y, w, h))
		}
		return b.Build(), true
	case "circle":
		cx, _ := parseLength(node.attrs["cx"], vpW, fontSize, e.dpi)
		cy, _ := parseLength(node.attrs["cy"], vpH, fontSize, e.dpi)
		r, _ := parseLength(node.attrs["r"], math.Hypot(vpW, vpH)/math.Sqrt2, fontSize, e.dpi)
		if r <= 0 {
			return gfxgo.Path{}, true
		}
		var b gfxgo.PathBuilder
		b.AddCircle(gfxgo.Pt(cx, cy), r)
		return b.Build(), true
	case "ellipse":
		cx, _ := parseLength(node.attrs["cx"], vpW, fontSize, e.dpi)
		cy, _ := parseLength(node.attrs["cy"], vpH, fontSize, e.dpi)
		rx, _ := parseLength(node.attrs["rx"], vpW, fontSize, e.dpi)
		ry, _ := parseLength(node.attrs["ry"], vpH, fontSize, e.dpi)
		if rx <= 0 || ry <= 0 {
			return gfxgo.Path{}, true
		}
		var b gfxgo.PathBuilder
		b.AddEllipse(gfxgo.Pt(cx, cy), rx, ry)
		return b.Build(), true
	case "line":
		x1, _ := parseLength(node.attrs["x1"], vpW, fontSize, e.dpi)
		y1, _ := parseLength(node.attrs["y1"], vpH, fontSize, e.dpi)
		x2, _ := parseLength(node.attrs["x2"], vpW, fontSize, e.dpi)
		y2, _ := parseLength(node.attrs["y2"], vpH, fontSize, e.dpi)
		var b gfxgo.PathBuilder
		b.MoveTo(gfxgo.Pt(x1, y1))
		b.LineTo(gfxgo.Pt(x2, y2))
		return b.Build(), true
	case "polyline", "polygon":
		nums := parseNumberList(node.attrs["points"])
		if len(nums) < 4 {
			return gfxgo.Path{}, true
		}
		var b gfxgo.PathBuilder
		b.MoveTo(gfxgo.Pt(nums[0], nums[1]))
		for i := 2; i+1 < len(nums); i += 2 {
			b.LineTo(gfxgo.Pt(nums[i], nums[i+1]))
		}
		if node.tag == "polygon" {
			b.Close()
		}
		return b.Build(), true
	default:
		return gfxgo.Path{}, false
	}
}

// drawShape 按SVG 2 paint-order顺序绘制路径填充与描边
// 入参: rec 场景录制器, path 目标路径, st 样式, vpW 视口宽, vpH 视口高
// 返回: error 画刷求值错误
func (e *evaluator) drawShape(rec *gfxgo.Recorder, path gfxgo.Path, st computedStyle, vpW, vpH float64) error {
	bbox := path.Bounds()
	drawFill := func() error {
		if st.fillOpacity <= 0 {
			return nil
		}
		paint, ok, err := e.resolvePaint(st.fill, st.fillOpacity, st.color, bbox, vpW, vpH)
		if err != nil || !ok {
			return err
		}
		rec.Fill(path, st.fillRule, paint)
		return nil
	}
	drawStroke := func() error {
		if st.strokeOpacity <= 0 || strings.EqualFold(strings.TrimSpace(st.stroke), "none") {
			return nil
		}
		vpDiag := math.Hypot(vpW, vpH) / math.Sqrt2
		width, okW := parseLength(st.strokeWidth, vpDiag, st.fontSize, e.dpi)
		if !okW || width <= 0 {
			return nil
		}
		paint, ok, err := e.resolvePaint(st.stroke, st.strokeOpacity, st.color, bbox, vpW, vpH)
		if err != nil || !ok {
			return err
		}
		style := gfxgo.StrokeStyle{
			Width:      width,
			Cap:        st.strokeCap,
			Join:       st.strokeJoin,
			MiterLimit: new(st.strokeMiterLimit),
			Hairline:   strings.Contains(st.vectorEffect, "non-scaling-stroke"),
		}
		if dash := strings.TrimSpace(st.strokeDashArray); dash != "" && !strings.EqualFold(dash, "none") {
			if nums := parseNumberList(dash); len(nums) > 0 {
				style.Dashes = nums
				if off, okOff := parseLength(st.strokeDashOffset, vpDiag, st.fontSize, e.dpi); okOff {
					style.DashOffset = off
				}
			}
		}
		rec.Stroke(path, style, paint)
		return nil
	}
	if strokeBeforeFill(st.paintOrder) {
		if err := drawStroke(); err != nil {
			return err
		}
		return drawFill()
	}
	if err := drawFill(); err != nil {
		return err
	}
	return drawStroke()
}

// strokeBeforeFill 判断SVG 2 paint-order属性是否要求描边先于填充绘制
// 入参: order paint-order属性值
// 返回: bool 是否先描边后填充
func strokeBeforeFill(order string) bool {
	if order == "" || order == "normal" {
		return false
	}
	for tok := range strings.FieldsSeq(order) {
		switch tok {
		case "stroke":
			return true
		case "fill":
			return false
		}
	}
	return false
}

// resolvePaint 将SVG fill或stroke属性解析为gfxgo.Paint（支持纯色、渐变与底纹及回退色）
// 入参: raw 画刷属性文本, opacity 独立透明度, curColor 当前color, bbox 元素包围盒, vpW 视口宽, vpH 视口高
// 返回: gfxgo.Paint 着色器, bool 是否可见有效, error 求值错误
func (e *evaluator) resolvePaint(raw string, opacity float32, curColor gfxgo.Color, bbox gfxgo.Rect, vpW, vpH float64) (gfxgo.Paint, bool, error) {
	refID, col, hasCol, isNone := parsePaintValue(raw, curColor)
	if isNone {
		return gfxgo.Paint{}, false, nil
	}
	if refID != "" {
		if defNode := e.doc.defs[refID]; defNode != nil {
			switch defNode.tag {
			case "lineargradient":
				if p, ok := e.resolveLinearGradient(defNode, opacity, curColor, bbox, vpW, vpH); ok {
					return p, true, nil
				}
			case "radialgradient":
				if p, ok := e.resolveRadialGradient(defNode, opacity, curColor, bbox, vpW, vpH); ok {
					return p, true, nil
				}
			case "pattern":
				p, ok, err := e.resolvePattern(defNode, opacity, curColor, bbox, vpW, vpH)
				if err != nil || ok {
					return p, ok, err
				}
			}
		}
	}
	if hasCol {
		c := col.MulAlpha(opacity)
		if c.A <= 0 {
			return gfxgo.Paint{}, false, nil
		}
		return gfxgo.Solid(c), true, nil
	}
	return gfxgo.Paint{}, false, nil
}

// collectGradientChain 沿href继承链从子到父收集渐变定义节点并自动打断循环引用
// 入参: node 起始渐变节点
// 返回: []*svgNode 从具体节点到根模板的节点链
func (e *evaluator) collectGradientChain(node *svgNode) []*svgNode {
	var chain []*svgNode
	visited := make(map[*svgNode]bool)
	cur := node
	for cur != nil && !visited[cur] {
		visited[cur] = true
		chain = append(chain, cur)
		ref := strings.TrimPrefix(strings.TrimSpace(cur.attrs["href"]), "#")
		if ref == "" {
			break
		}
		next := e.doc.defs[ref]
		if next == nil || (next.tag != "lineargradient" && next.tag != "radialgradient") {
			break
		}
		cur = next
	}
	return chain
}

// chainAttr 在继承链中查找首个非空属性值
// 入参: chain 节点继承链, key 小写属性名
// 返回: string 属性值, bool 是否存在
func chainAttr(chain []*svgNode, key string) (string, bool) {
	for _, n := range chain {
		if v := strings.TrimSpace(n.attrs[key]); v != "" {
			return v, true
		}
	}
	return "", false
}

// resolveGradientStops 从渐变继承链提取规范化色标序列并应用画刷透明度
// 入参: chain 渐变节点继承链, opacity 画刷透明度, curColor 当前color
// 返回: []gfxgo.ColorStop 色标序列
func (e *evaluator) resolveGradientStops(chain []*svgNode, opacity float32, curColor gfxgo.Color) []gfxgo.ColorStop {
	var stopNodes []*svgNode
	var stopParent *svgNode
	for _, n := range chain {
		for _, ch := range n.children {
			if ch.tag == "stop" {
				stopNodes = append(stopNodes, ch)
			}
		}
		if len(stopNodes) > 0 {
			stopParent = n
			break
		}
	}
	if len(stopNodes) == 0 {
		return nil
	}
	stops := make([]gfxgo.ColorStop, 0, len(stopNodes))
	lastOff := 0.0
	var stopChain [2]*svgNode
	stopChain[0] = stopParent
	for _, sn := range stopNodes {
		off := lastOff
		if rawOff := strings.TrimSpace(sn.attrs["offset"]); rawOff != "" {
			if v, ok := parsePercentUnit(rawOff); ok {
				off = max(v, lastOff)
			}
		}
		lastOff = off
		colStr := sn.attrs["stop-color"]
		opStr := sn.attrs["stop-opacity"]
		if len(e.doc.rules) > 0 {
			stopChain[1] = sn
			for _, mr := range e.matchCSSRules(sn, stopChain[:]) {
				if v, ok := mr.decls["stop-color"]; ok {
					colStr = v
				}
				if v, ok := mr.decls["stop-opacity"]; ok {
					opStr = v
				}
			}
		}
		if v, ok := sn.inline["stop-color"]; ok {
			colStr = v
		}
		col := gfxgo.Black
		if colStr != "" {
			if parsed, ok := parseColor(colStr, curColor); ok {
				col = parsed
			}
		}
		stopOp := float32(1)
		if v, ok := sn.inline["stop-opacity"]; ok {
			opStr = v
		}
		if opStr != "" {
			if op, ok := parseOpacity(opStr); ok {
				stopOp = op
			}
		}
		stops = append(stops, gfxgo.ColorStop{Offset: off, Color: col.MulAlpha(stopOp * opacity)})
	}
	return stops
}

// resolveLinearGradient 解析<linearGradient>及其href继承链为gfxgo线性渐变
// 入参: node 渐变节点, opacity 透明度, curColor 当前color, bbox 元素包围盒, vpW 视口宽, vpH 视口高
// 返回: gfxgo.Paint 线性渐变着色器, bool 是否有效
func (e *evaluator) resolveLinearGradient(node *svgNode, opacity float32, curColor gfxgo.Color, bbox gfxgo.Rect, vpW, vpH float64) (gfxgo.Paint, bool) {
	chain := e.collectGradientChain(node)
	stops := e.resolveGradientStops(chain, opacity, curColor)
	if len(stops) == 0 {
		return gfxgo.Paint{}, false
	}
	units, _ := chainAttr(chain, "gradientunits")
	userSpace := strings.EqualFold(units, "userSpaceOnUse")
	refX, refY := 1.0, 1.0
	if userSpace {
		refX, refY = vpW, vpH
	} else if bbox.Empty() {
		return gfxgo.Paint{}, false
	}
	x1, y1, x2, y2 := 0.0, 0.0, refX, 0.0
	if raw, ok := chainAttr(chain, "x1"); ok {
		if v, vok := parseLength(raw, refX, 16, e.dpi); vok {
			x1 = v
		}
	}
	if raw, ok := chainAttr(chain, "y1"); ok {
		if v, vok := parseLength(raw, refY, 16, e.dpi); vok {
			y1 = v
		}
	}
	if raw, ok := chainAttr(chain, "x2"); ok {
		if v, vok := parseLength(raw, refX, 16, e.dpi); vok {
			x2 = v
		}
	}
	if raw, ok := chainAttr(chain, "y2"); ok {
		if v, vok := parseLength(raw, refY, 16, e.dpi); vok {
			y2 = v
		}
	}
	spread := parseSpreadMethod(chain)
	paint := gfxgo.LinearGradient(gfxgo.Pt(x1, y1), gfxgo.Pt(x2, y2), stops, spread)
	mat := gfxgo.Identity()
	if !userSpace {
		mat = gfxgo.Translate(bbox.Min.X, bbox.Min.Y).Mul(gfxgo.Scale(bbox.Width(), bbox.Height()))
	}
	if tr, ok := chainAttr(chain, "gradienttransform"); ok {
		mat = mat.Mul(parseTransform(tr))
	}
	paint.Gradient.Matrix = mat
	return paint, true
}

// resolveRadialGradient 解析<radialGradient>及其href继承链为gfxgo双圆径向渐变
// 入参: node 渐变节点, opacity 透明度, curColor 当前color, bbox 元素包围盒, vpW 视口宽, vpH 视口高
// 返回: gfxgo.Paint 径向渐变着色器, bool 是否有效
func (e *evaluator) resolveRadialGradient(node *svgNode, opacity float32, curColor gfxgo.Color, bbox gfxgo.Rect, vpW, vpH float64) (gfxgo.Paint, bool) {
	chain := e.collectGradientChain(node)
	stops := e.resolveGradientStops(chain, opacity, curColor)
	if len(stops) == 0 {
		return gfxgo.Paint{}, false
	}
	units, _ := chainAttr(chain, "gradientunits")
	userSpace := strings.EqualFold(units, "userSpaceOnUse")
	refX, refY, refR := 1.0, 1.0, 1.0
	if userSpace {
		refX, refY = vpW, vpH
		refR = math.Hypot(vpW, vpH) / math.Sqrt2
	} else if bbox.Empty() {
		return gfxgo.Paint{}, false
	}
	cx, cy, r := 0.5*refX, 0.5*refY, 0.5*refR
	if raw, ok := chainAttr(chain, "cx"); ok {
		if v, vok := parseLength(raw, refX, 16, e.dpi); vok {
			cx = v
		}
	}
	if raw, ok := chainAttr(chain, "cy"); ok {
		if v, vok := parseLength(raw, refY, 16, e.dpi); vok {
			cy = v
		}
	}
	if raw, ok := chainAttr(chain, "r"); ok {
		if v, vok := parseLength(raw, refR, 16, e.dpi); vok && v >= 0 {
			r = v
		}
	}
	fx, fy, fr := cx, cy, 0.0
	if raw, ok := chainAttr(chain, "fx"); ok {
		if v, vok := parseLength(raw, refX, 16, e.dpi); vok {
			fx = v
		}
	}
	if raw, ok := chainAttr(chain, "fy"); ok {
		if v, vok := parseLength(raw, refY, 16, e.dpi); vok {
			fy = v
		}
	}
	if raw, ok := chainAttr(chain, "fr"); ok {
		if v, vok := parseLength(raw, refR, 16, e.dpi); vok && v >= 0 {
			fr = v
		}
	}
	spread := parseSpreadMethod(chain)
	paint := gfxgo.RadialGradient(gfxgo.Pt(fx, fy), fr, gfxgo.Pt(cx, cy), r, stops, spread)
	mat := gfxgo.Identity()
	if !userSpace {
		mat = gfxgo.Translate(bbox.Min.X, bbox.Min.Y).Mul(gfxgo.Scale(bbox.Width(), bbox.Height()))
	}
	if tr, ok := chainAttr(chain, "gradienttransform"); ok {
		mat = mat.Mul(parseTransform(tr))
	}
	paint.Gradient.Matrix = mat
	return paint, true
}

// parseSpreadMethod 从渐变继承链解析SVG spreadMethod延展模式
// 入参: chain 渐变节点链
// 返回: gfxgo.SpreadMode 延展模式
func parseSpreadMethod(chain []*svgNode) gfxgo.SpreadMode {
	if raw, ok := chainAttr(chain, "spreadmethod"); ok {
		switch strings.ToLower(raw) {
		case "reflect":
			return gfxgo.SpreadReflect
		case "repeat":
			return gfxgo.SpreadRepeat
		}
	}
	return gfxgo.SpreadPad
}

// resolvePattern 解析<pattern>平铺底纹及其href继承链为gfxgo.PaintPattern
// 入参: node pattern节点, opacity 透明度, curColor 当前color, bbox 元素包围盒, vpW 视口宽, vpH 视口高
// 返回: gfxgo.Paint 底纹着色器, bool 是否有效, error 求值错误
func (e *evaluator) resolvePattern(node *svgNode, opacity float32, curColor gfxgo.Color, bbox gfxgo.Rect, vpW, vpH float64) (gfxgo.Paint, bool, error) {
	if node.id != "" && e.activeIDs[node.id] {
		return gfxgo.Paint{}, false, nil
	}
	if node.id != "" {
		e.activeIDs[node.id] = true
		defer delete(e.activeIDs, node.id)
	}
	var chain []*svgNode
	visited := make(map[*svgNode]bool)
	for cur := node; cur != nil && !visited[cur]; {
		visited[cur] = true
		chain = append(chain, cur)
		ref := strings.TrimPrefix(strings.TrimSpace(cur.attrs["href"]), "#")
		if ref == "" {
			break
		}
		next := e.doc.defs[ref]
		if next == nil || next.tag != "pattern" {
			break
		}
		cur = next
	}
	units, _ := chainAttr(chain, "patternunits")
	userSpace := strings.EqualFold(units, "userSpaceOnUse")
	refX, refY := 1.0, 1.0
	if userSpace {
		refX, refY = vpW, vpH
	} else if bbox.Empty() {
		return gfxgo.Paint{}, false, nil
	}
	px, py, pw, ph := 0.0, 0.0, 0.0, 0.0
	if raw, ok := chainAttr(chain, "x"); ok {
		px, _ = parseLength(raw, refX, 16, e.dpi)
	}
	if raw, ok := chainAttr(chain, "y"); ok {
		py, _ = parseLength(raw, refY, 16, e.dpi)
	}
	if raw, ok := chainAttr(chain, "width"); ok {
		pw, _ = parseLength(raw, refX, 16, e.dpi)
	}
	if raw, ok := chainAttr(chain, "height"); ok {
		ph, _ = parseLength(raw, refY, 16, e.dpi)
	}
	if !userSpace {
		px = bbox.Min.X + px*bbox.Width()
		py = bbox.Min.Y + py*bbox.Height()
		pw *= bbox.Width()
		ph *= bbox.Height()
	}
	if pw <= 0 || ph <= 0 {
		return gfxgo.Paint{}, false, nil
	}
	var contentNode *svgNode
	for _, n := range chain {
		if len(n.children) > 0 {
			contentNode = n
			break
		}
	}
	if contentNode == nil {
		return gfxgo.Paint{}, false, nil
	}
	subRec := gfxgo.NewRecorder()
	if opacity < 1-1e-4 {
		subRec.PushLayer(gfxgo.LayerSpec{Opacity: new(opacity), Isolated: true})
	}
	childW, childH := pw, ph
	if vbRaw, ok := chainAttr(chain, "viewbox"); ok {
		if vb, vok := parseViewBox(vbRaw); vok {
			par, _ := chainAttr(chain, "preserveaspectratio")
			subRec.Concat(computeViewBoxMatrix(vb, gfxgo.RectXYWH(0, 0, pw, ph), par))
			childW, childH = vb.Width(), vb.Height()
		}
	} else if cUnits, ok := chainAttr(chain, "patterncontentunits"); ok && strings.EqualFold(cUnits, "objectBoundingBox") && !bbox.Empty() {
		subRec.Concat(gfxgo.Scale(bbox.Width(), bbox.Height()))
		childW, childH = 1, 1
	}
	savedChain := e.chain
	e.chain = []*svgNode{contentNode}
	st := e.resolveStyle(contentNode, defaultStyle(curColor), e.chain)
	var patErr error
	for _, ch := range contentNode.children {
		if patErr = e.evalNode(subRec, ch, st, childW, childH); patErr != nil {
			break
		}
	}
	e.chain = savedChain
	if patErr != nil {
		return gfxgo.Paint{}, false, patErr
	}
	if opacity < 1-1e-4 {
		subRec.PopLayer()
	}
	mat := gfxgo.Identity()
	if tr, ok := chainAttr(chain, "patterntransform"); ok {
		mat = parseTransform(tr)
	}
	if px != 0 || py != 0 {
		mat = mat.Mul(gfxgo.Translate(px, py))
	}
	return gfxgo.PatternPaint(gfxgo.PatternSpec{
		Scene:  subRec.Finish(),
		Bounds: gfxgo.RectXYWH(0, 0, pw, ph),
		XStep:  pw,
		YStep:  ph,
		Matrix: mat,
		Filter: gfxgo.FilterBilinear,
	}), true, nil
}

// resolveClipPath 解析<clipPath>定义及其嵌套裁剪为合并后的gfxgo.Path与裁剪规则
// 入参: id clipPath定义ID, bbox 目标元素包围盒, vpW 视口宽, vpH 视口高
// 返回: gfxgo.Path 裁剪路径, gfxgo.FillRule 裁剪填充规则, bool 是否有效
func (e *evaluator) resolveClipPath(id string, bbox gfxgo.Rect, vpW, vpH float64) (gfxgo.Path, gfxgo.FillRule, bool) {
	if e.activeIDs[id] {
		return gfxgo.Path{}, gfxgo.FillNonZero, false
	}
	node := e.doc.defs[id]
	if node == nil || node.tag != "clippath" {
		return gfxgo.Path{}, gfxgo.FillNonZero, false
	}
	e.activeIDs[id] = true
	defer delete(e.activeIDs, id)
	objBox := strings.EqualFold(strings.TrimSpace(node.attrs["clippathunits"]), "objectBoundingBox")
	if objBox && bbox.Empty() {
		return gfxgo.Path{}, gfxgo.FillNonZero, false
	}
	cW, cH := vpW, vpH
	if objBox {
		cW, cH = 1, 1
	}
	var pb gfxgo.PathBuilder
	rule := gfxgo.FillNonZero
	e.collectClipShapes(&pb, &rule, node, gfxgo.Identity(), cW, cH)
	path := pb.Build()
	if path.Empty() {
		return gfxgo.Path{}, gfxgo.FillNonZero, false
	}
	if objBox {
		path = path.Transform(gfxgo.Translate(bbox.Min.X, bbox.Min.Y).Mul(gfxgo.Scale(bbox.Width(), bbox.Height())))
	}
	if tr := strings.TrimSpace(node.attrs["transform"]); tr != "" {
		path = path.Transform(parseTransform(tr))
	}
	if nested, _, ok := extractURLRef(node.attrs["clip-path"]); ok && nested != "" {
		if outer, _, ook := e.resolveClipPath(nested, bbox, vpW, vpH); ook && !outer.Empty() {
			if inter, err := gfxgo.Combine(path, outer, gfxgo.BoolIntersect, 0.01); err == nil {
				path = inter
			}
		}
	}
	return path, rule, !path.Empty()
}

// collectClipShapes 递归收集<clipPath>内的基础图元与<use>引用路径
// 入参: pb 路径构造器, rule 裁剪规则指针, parent 容器节点, mat 累计矩阵, vpW 视口宽, vpH 视口高
func (e *evaluator) collectClipShapes(pb *gfxgo.PathBuilder, rule *gfxgo.FillRule, parent *svgNode, mat gfxgo.Matrix, vpW, vpH float64) {
	for _, ch := range parent.children {
		m := mat
		if tr := strings.TrimSpace(ch.attrs["transform"]); tr != "" {
			m = m.Mul(parseTransform(tr))
		}
		if strings.EqualFold(strings.TrimSpace(ch.attrs["clip-rule"]), "evenodd") || strings.EqualFold(strings.TrimSpace(ch.inline["clip-rule"]), "evenodd") {
			*rule = gfxgo.FillEvenOdd
		}
		if ch.tag == "use" {
			ref := strings.TrimPrefix(strings.TrimSpace(ch.attrs["href"]), "#")
			if ref == "" || e.activeIDs[ref] {
				continue
			}
			if target := e.doc.defs[ref]; target != nil {
				e.activeIDs[ref] = true
				um := m
				ux, _ := parseLength(ch.attrs["x"], vpW, 16, e.dpi)
				uy, _ := parseLength(ch.attrs["y"], vpH, 16, e.dpi)
				if ux != 0 || uy != 0 {
					um = um.Mul(gfxgo.Translate(ux, uy))
				}
				if p, ok := e.buildShapePath(target, 16, vpW, vpH); ok && !p.Empty() {
					if ttr := strings.TrimSpace(target.attrs["transform"]); ttr != "" {
						um = um.Mul(parseTransform(ttr))
					}
					pb.AddPath(p, um)
				}
				delete(e.activeIDs, ref)
			}
			continue
		}
		if p, ok := e.buildShapePath(ch, 16, vpW, vpH); ok && !p.Empty() {
			pb.AddPath(p, m)
		}
	}
}

// resolveSoftMask 解析<mask>定义（支持alpha与luminance模式及objectBoundingBox）为gfxgo.SoftMask
// 入参: id mask定义ID, bbox 目标元素包围盒, vpW 视口宽, vpH 视口高
// 返回: *gfxgo.SoftMask 软蒙版配置, error 求值错误
func (e *evaluator) resolveSoftMask(id string, bbox gfxgo.Rect, vpW, vpH float64) (*gfxgo.SoftMask, error) {
	if e.activeIDs[id] {
		return nil, nil
	}
	node := e.doc.defs[id]
	if node == nil || node.tag != "mask" {
		return nil, nil
	}
	e.activeIDs[id] = true
	defer delete(e.activeIDs, id)
	savedChain := e.chain
	e.chain = []*svgNode{node}
	st := e.resolveStyle(node, defaultStyle(gfxgo.Black), e.chain)
	mode := gfxgo.MaskLuminosity
	if st.maskType == "alpha" {
		mode = gfxgo.MaskAlpha
	}
	subRec := gfxgo.NewRecorder()
	cW, cH := vpW, vpH
	if strings.EqualFold(strings.TrimSpace(node.attrs["maskcontentunits"]), "objectBoundingBox") && !bbox.Empty() {
		subRec.Concat(gfxgo.Translate(bbox.Min.X, bbox.Min.Y).Mul(gfxgo.Scale(bbox.Width(), bbox.Height())))
		cW, cH = 1, 1
	}
	var maskErr error
	for _, ch := range node.children {
		if maskErr = e.evalNode(subRec, ch, st, cW, cH); maskErr != nil {
			break
		}
	}
	e.chain = savedChain
	if maskErr != nil {
		return nil, maskErr
	}
	return &gfxgo.SoftMask{
		Scene:  subRec.Finish(),
		Mode:   mode,
		Matrix: gfxgo.Identity(),
	}, nil
}
