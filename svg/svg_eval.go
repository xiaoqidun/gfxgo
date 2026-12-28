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
	"errors"
	"image"
	"image/color"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"maps"
	"math"
	"net/url"
	"slices"
	"strings"

	"github.com/xiaoqidun/gfxgo"
)

// clipPath引用解析状态枚举
const (
	clipStatusInvalid clipResolveStatus = iota
	clipStatusValid
	clipStatusEmpty
)

// clipResolveStatus 区分clipPath引用无效、有效非空与有效但空裁剪三种语义状态
type clipResolveStatus uint8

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
	transform        string
	overflow         string
}

// clipShapeItem 保存clipPath内单个可见子形状的变换后路径与其独立裁剪规则
type clipShapeItem struct {
	path gfxgo.Path
	rule gfxgo.FillRule
}

// matchedRule 记录命中的CSS规则及其最高匹配特异性用于按标准排序
type matchedRule struct {
	spec      int
	order     int
	decls     map[string]string
	important map[string]string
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
	depth      int
	steps      int
	imageCache map[string]*gfxgo.Surface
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
	st.transform = ""
	st.overflow = ""
	return st
}

// applyInheritProp 将显式inherit关键字属性从父样式显式复制至当前样式
// 入参: st 目标样式指针, k 小写属性名, parent 父样式
func applyInheritProp(st *computedStyle, k string, parent computedStyle) {
	switch k {
	case "color":
		st.color = parent.color
	case "fill":
		st.fill = parent.fill
	case "fill-opacity":
		st.fillOpacity = parent.fillOpacity
	case "fill-rule":
		st.fillRule = parent.fillRule
	case "clip-rule":
		st.clipRule = parent.clipRule
	case "stroke":
		st.stroke = parent.stroke
	case "stroke-width":
		st.strokeWidth = parent.strokeWidth
	case "stroke-opacity":
		st.strokeOpacity = parent.strokeOpacity
	case "stroke-linecap":
		st.strokeCap = parent.strokeCap
	case "stroke-linejoin":
		st.strokeJoin = parent.strokeJoin
	case "stroke-miterlimit":
		st.strokeMiterLimit = parent.strokeMiterLimit
	case "stroke-dasharray":
		st.strokeDashArray = parent.strokeDashArray
	case "stroke-dashoffset":
		st.strokeDashOffset = parent.strokeDashOffset
	case "vector-effect":
		st.vectorEffect = parent.vectorEffect
	case "paint-order":
		st.paintOrder = parent.paintOrder
	case "opacity":
		st.opacity = parent.opacity
	case "display":
		st.display = parent.display
	case "visibility":
		st.visibility = parent.visibility
	case "mix-blend-mode":
		st.mixBlendMode = parent.mixBlendMode
	case "isolation":
		st.isolated = parent.isolated
	case "clip-path":
		st.clipPath = parent.clipPath
	case "mask":
		st.mask = parent.mask
	case "mask-type":
		st.maskType = parent.maskType
	case "filter":
		st.filter = parent.filter
	case "image-rendering":
		st.imageRendering = parent.imageRendering
	case "font-family":
		st.fontFamily = parent.fontFamily
	case "font-size":
		st.fontSize = parent.fontSize
	case "font-weight":
		st.fontWeight = parent.fontWeight
	case "font-style":
		st.fontStyle = parent.fontStyle
	case "text-anchor":
		st.textAnchor = parent.textAnchor
	case "transform":
		st.transform = parent.transform
	case "overflow":
		st.overflow = parent.overflow
	}
}

// isValidPaintAttr 判断fill或stroke属性值语法是否合法，防止非法值覆写继承画刷
// 入参: raw 画刷属性值
// 返回: bool 是否合法有效
func isValidPaintAttr(raw string) bool {
	s := strings.TrimSpace(raw)
	if s == "" {
		return false
	}
	if strings.EqualFold(s, "none") {
		return true
	}
	if _, rest, ok := extractURLRef(s); ok {
		rest = strings.TrimSpace(rest)
		if rest == "" || strings.EqualFold(rest, "none") {
			return true
		}
		_, okCol := parseColor(rest, gfxgo.Black)
		return okCol
	}
	_, ok := parseColor(s, gfxgo.Black)
	return ok
}

// parseDashArray 按SVG规范解析带可选单位的stroke-dasharray列表，含负值或非法项时整体无效
// 入参: raw 虚线属性文本, vpDiag 视口对角参考长度, fontSize 当前字号, dpi 分辨率
// 返回: []float64 虚线步长切片, bool 是否有效
func parseDashArray(raw string, vpDiag, fontSize, dpi float64) ([]float64, bool) {
	fields := strings.FieldsFunc(raw, func(r rune) bool {
		return r == ',' || r == ' ' || r == '\t' || r == '\n' || r == '\r'
	})
	if len(fields) == 0 {
		return nil, false
	}
	dashes := make([]float64, 0, len(fields))
	for _, tok := range fields {
		v, ok := parseLength(tok, vpDiag, fontSize, dpi)
		if !ok || v < 0 {
			return nil, false
		}
		dashes = append(dashes, v)
	}
	return dashes, len(dashes) > 0
}

// buildNodeChain 沿父指针构造从文档根到目标节点的完整祖先路径
// 入参: dst 可复用目标缓冲, node 目标节点
// 返回: []*svgNode 从根到目标节点的路径切片
func buildNodeChain(dst []*svgNode, node *svgNode) []*svgNode {
	out := dst[:0]
	for cur := node; cur != nil; cur = cur.parent {
		out = append(out, cur)
	}
	slices.Reverse(out)
	return out
}

// applyStyleProp 将单条样式或表现属性应用至计算样式结构体，非法值不覆写已有或继承状态
// 入参: st 目标样式指针, k 小写属性名, v 属性值, parent 父样式, dpi 分辨率
func applyStyleProp(st *computedStyle, k, v string, parent computedStyle, dpi float64) {
	val := strings.TrimSpace(v)
	if val == "" {
		return
	}
	if strings.EqualFold(val, "inherit") {
		applyInheritProp(st, k, parent)
		return
	}
	switch k {
	case "color":
		if c, ok := parseColor(val, parent.color); ok {
			st.color = c
		}
	case "fill":
		if isValidPaintAttr(val) {
			st.fill = val
		}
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
		if isValidPaintAttr(val) {
			st.stroke = val
		}
	case "stroke-width":
		if w, ok := parseLength(val, 100, st.fontSize, dpi); ok && w >= 0 {
			st.strokeWidth = val
		}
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
		switch strings.ToLower(val) {
		case "visible", "hidden", "collapse":
			st.visibility = strings.ToLower(val)
		}
	case "mix-blend-mode":
		if bm, ok := parseBlendModeChecked(val); ok {
			st.mixBlendMode = bm
		}
	case "isolation":
		if strings.EqualFold(val, "isolate") {
			st.isolated = true
		} else if strings.EqualFold(val, "auto") {
			st.isolated = false
		}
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
	case "transform":
		if strings.EqualFold(val, "none") {
			st.transform = ""
		} else {
			st.transform = val
		}
	case "overflow":
		st.overflow = strings.ToLower(val)
	}
}

// collectNodeText 按XML文档顺序递归拼接<text>与子<tspan>中的字符文本
// 入参: sb 字符串构建器, node 当前节点
func collectNodeText(sb *strings.Builder, node *svgNode) {
	if node.text != "" {
		sb.WriteString(node.text)
	}
	for _, ch := range node.children {
		switch ch.tag {
		case "#text":
			sb.WriteString(ch.text)
		case "tspan", "a":
			collectNodeText(sb, ch)
		}
	}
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

// parseColorInterpValue 将color-interpolation属性值解析为渐变插值空间
// 入参: raw 属性值文本
// 返回: gfxgo.GradientInterpolation 渐变插值空间, bool 是否为有效值
func parseColorInterpValue(raw string) (gfxgo.GradientInterpolation, bool) {
	v := strings.TrimSpace(raw)
	if v == "" {
		return gfxgo.GradientInterpSRGB, false
	}
	if strings.EqualFold(v, "linearRGB") {
		return gfxgo.GradientInterpLinear, true
	}
	if strings.EqualFold(v, "sRGB") || strings.EqualFold(v, "auto") {
		return gfxgo.GradientInterpSRGB, true
	}
	return gfxgo.GradientInterpSRGB, false
}

// BuildScene 根据已解析的Document树按解码选项构建不可变gfxgo.Scene
// 入参: ctx 取消上下文, opts 解码与扩展回调选项
// 返回: *gfxgo.Scene 场景对象, error 求值、限额或取消错误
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
	defW := opts.DefaultWidth
	if defW <= 0 {
		defW = d.defaultW
	}
	if defW <= 0 {
		defW = 300
	}
	defH := opts.DefaultHeight
	if defH <= 0 {
		defH = d.defaultH
	}
	if defH <= 0 {
		defH = 150
	}
	docW, docH := d.width, d.height
	if dpi != d.dpi || defW != d.defaultW || defH != d.defaultH {
		docW, docH = resolveViewportDims(d.root, d.viewBox, d.hasViewBox, dpi, defW, defH)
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
	if rootStyle.display == "none" || rootStyle.opacity <= 0 {
		return rec.Finish(), nil
	}
	vpW, vpH := docW, docH
	if d.hasViewBox {
		vpW, vpH = d.viewBox.Width(), d.viewBox.Height()
	}
	evalRootContent := func(dst *gfxgo.Recorder) error {
		hasVBMat := false
		if d.hasViewBox && docW > 0 && docH > 0 {
			m := computeViewBoxMatrix(d.viewBox, gfxgo.RectXYWH(0, 0, docW, docH), d.preserveAspectRatio)
			if !m.IsIdentity() {
				dst.Save()
				dst.Concat(m)
				hasVBMat = true
			}
		}
		var err error
		for _, child := range d.root.children {
			if err = ev.evalNode(dst, child, rootStyle, vpW, vpH); err != nil {
				break
			}
		}
		if hasVBMat {
			dst.Restore()
		}
		return err
	}
	var preRecScene *gfxgo.Scene
	var elemBBox gfxgo.Rect
	if rootStyle.clipPath != "" || rootStyle.mask != "" {
		subRec := gfxgo.NewRecorder()
		if err := evalRootContent(subRec); err != nil {
			return nil, err
		}
		preRecScene = subRec.Finish()
		elemBBox = preRecScene.Bounds()
	}
	layerSpec, needLayer, emptyClip, err := ev.buildNodeLayerSpec(rootStyle, elemBBox, docW, docH)
	if err != nil {
		return nil, err
	}
	if emptyClip {
		return rec.Finish(), nil
	}
	hasRootTransform := false
	if tr := strings.TrimSpace(rootStyle.transform); tr != "" {
		if m := parseTransform(tr); !m.IsIdentity() {
			rec.Save()
			rec.Concat(m)
			hasRootTransform = true
		}
	}
	if needLayer {
		rec.PushLayer(layerSpec)
	}
	var evalErr error
	if preRecScene != nil {
		if !preRecScene.Empty() {
			rec.DrawScene(preRecScene, gfxgo.Identity(), 1)
		}
	} else {
		evalErr = evalRootContent(rec)
	}
	if needLayer {
		rec.PopLayer()
	}
	if hasRootTransform {
		rec.Restore()
	}
	if evalErr != nil {
		return nil, evalErr
	}
	return rec.Finish(), nil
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
		for i := range bucket {
			cand := &bucket[i]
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
			r := &rules[ri]
			matched = append(matched, matchedRule{spec: cand.sel.spec, order: r.order, decls: r.decls, important: r.important})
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

// resolveStyle 按表现属性、匹配<style>普通与!important规则及内联style两遍级联优先级合并节点样式
// 入参: node 目标节点, parent 父样式, chain 从根到当前节点的祖先路径
// 返回: computedStyle 最终计算样式
func (e *evaluator) resolveStyle(node *svgNode, parent computedStyle, chain []*svgNode) computedStyle {
	st := inheritStyle(parent)
	if len(node.attrs) > 0 {
		for k, v := range node.attrs {
			applyStyleProp(&st, k, v, parent, e.dpi)
		}
	}
	var matched []matchedRule
	hasImportantRule := false
	if len(e.doc.rules) > 0 {
		matched = e.matchCSSRules(node, chain)
		for i := range matched {
			mr := &matched[i]
			if len(mr.decls) > 0 {
				for k, v := range mr.decls {
					applyStyleProp(&st, k, v, parent, e.dpi)
				}
			}
			if len(mr.important) > 0 {
				hasImportantRule = true
			}
		}
	}
	if len(node.inline) > 0 {
		for k, v := range node.inline {
			applyStyleProp(&st, k, v, parent, e.dpi)
		}
	}
	if hasImportantRule {
		for i := range matched {
			mr := &matched[i]
			if len(mr.important) > 0 {
				for k, v := range mr.important {
					applyStyleProp(&st, k, v, parent, e.dpi)
				}
			}
		}
	}
	if len(node.inlineImportant) > 0 {
		for k, v := range node.inlineImportant {
			applyStyleProp(&st, k, v, parent, e.dpi)
		}
	}
	return st
}

// evalNode 求值单个SVG元素，按可选Limits实施深度与展开步数约束并分派图元求值
// 入参: rec 场景录制器, node 当前节点, parent 父样式, vpW 当前视口宽, vpH 当前视口高
// 返回: error 求值、限额或取消错误
func (e *evaluator) evalNode(rec *gfxgo.Recorder, node *svgNode, parent computedStyle, vpW, vpH float64) error {
	e.steps++
	if e.opts.Limits.MaxEdges > 0 && int64(e.steps) > e.opts.Limits.MaxEdges {
		return gfxgo.ErrLimit
	}
	if e.steps&127 == 0 {
		if err := e.ctx.Err(); err != nil {
			return err
		}
	}
	if e.opts.Limits.MaxLayers > 0 && e.depth >= e.opts.Limits.MaxLayers {
		return gfxgo.ErrLimit
	}
	switch node.tag {
	case "#text", "defs", "symbol", "style", "title", "desc", "metadata", "script",
		"lineargradient", "radialgradient", "pattern", "clippath", "mask", "filter":
		return nil
	}
	e.depth++
	prevChainLen := len(e.chain)
	e.chain = append(e.chain, node)
	err := e.evalNodeInChain(rec, node, parent, vpW, vpH)
	e.chain = e.chain[:prevChainLen]
	e.depth--
	return err
}

// evalNodeInChain 在已入栈的祖先链上下文中求值单个SVG元素及其子树
// 入参: rec 场景录制器, node 当前节点, parent 父样式, vpW 当前视口宽, vpH 当前视口高
// 返回: error 求值、限额或取消错误
func (e *evaluator) evalNodeInChain(rec *gfxgo.Recorder, node *svgNode, parent computedStyle, vpW, vpH float64) error {
	st := e.resolveStyle(node, parent, e.chain)
	if st.display == "none" || st.opacity <= 0 {
		return nil
	}
	hasTransform := false
	if tr := strings.TrimSpace(st.transform); tr != "" {
		if m := parseTransform(tr); !m.IsIdentity() {
			rec.Save()
			rec.Concat(m)
			hasTransform = true
		}
	}
	shapePath, isShape := e.buildShapePath(node, st.fontSize, vpW, vpH)
	visible := st.visibility != "hidden" && st.visibility != "collapse"
	var elemBBox gfxgo.Rect
	var preRecScene *gfxgo.Scene
	if isShape {
		elemBBox = shapePath.Bounds()
	} else if node.tag == "image" || node.tag == "foreignobject" {
		elemBBox = e.nodeBoxRect(node, st.fontSize, vpW, vpH)
	} else if st.clipPath != "" || st.mask != "" {
		subRec := gfxgo.NewRecorder()
		if err := e.evalNodeBody(subRec, node, st, shapePath, isShape, visible, vpW, vpH); err != nil {
			if hasTransform {
				rec.Restore()
			}
			return err
		}
		preRecScene = subRec.Finish()
		elemBBox = preRecScene.Bounds()
	}
	layerSpec, needLayer, emptyClip, err := e.buildNodeLayerSpec(st, elemBBox, vpW, vpH)
	if err != nil {
		if hasTransform {
			rec.Restore()
		}
		return err
	}
	if emptyClip {
		if hasTransform {
			rec.Restore()
		}
		return nil
	}
	if needLayer {
		rec.PushLayer(layerSpec)
	}
	var evalErr error
	if preRecScene != nil {
		if !preRecScene.Empty() {
			rec.DrawScene(preRecScene, gfxgo.Identity(), 1)
		}
	} else {
		evalErr = e.evalNodeBody(rec, node, st, shapePath, isShape, visible, vpW, vpH)
	}
	if needLayer {
		rec.PopLayer()
	}
	if hasTransform {
		rec.Restore()
	}
	return evalErr
}

// buildNodeLayerSpec 按计算样式与元素局部包围盒构造图层规格（含透明度、混合模式、裁剪、软蒙版与滤镜）
// 入参: st 元素计算样式, elemBBox 元素局部包围盒, vpW 视口宽, vpH 视口高
// 返回: gfxgo.LayerSpec 图层规格, bool 是否需要离屏或裁剪图层, bool 是否命中空裁剪应隐藏整元素, error 解析或限额错误
func (e *evaluator) buildNodeLayerSpec(st computedStyle, elemBBox gfxgo.Rect, vpW, vpH float64) (gfxgo.LayerSpec, bool, bool, error) {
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
		clipP, clipRule, status, err := e.resolveClipPath(st.clipPath, elemBBox, vpW, vpH)
		if err != nil {
			return gfxgo.LayerSpec{}, false, false, err
		}
		if status == clipStatusEmpty {
			return gfxgo.LayerSpec{}, false, true, nil
		}
		if status == clipStatusValid && !clipP.Empty() {
			layerSpec.Clip = clipP
			layerSpec.ClipRule = clipRule
			needLayer = true
		}
	}
	if st.mask != "" {
		sm, err := e.resolveSoftMask(st.mask, elemBBox, vpW, vpH)
		if err != nil {
			return gfxgo.LayerSpec{}, false, false, err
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
				return gfxgo.LayerSpec{}, false, false, err
			}
			if flt != nil {
				layerSpec.Filter = flt
				needLayer = true
			}
		}
	}
	return layerSpec, needLayer, false, nil
}

// evalNodeBody 求值单个SVG节点的主体绘制内容（不含节点自身变换与外层图层）
// 入参: rec 场景录制器, node 当前节点, st 计算样式, shapePath 预构建图形路径, isShape 是否基本图形, visible 是否可见, vpW 视口宽, vpH 视口高
// 返回: error 求值或取消错误
func (e *evaluator) evalNodeBody(rec *gfxgo.Recorder, node *svgNode, st computedStyle, shapePath gfxgo.Path, isShape, visible bool, vpW, vpH float64) error {
	switch {
	case isShape:
		if visible && !shapePath.Empty() {
			return e.drawShape(rec, shapePath, st, vpW, vpH)
		}
	case node.tag == "g" || node.tag == "a":
		for _, child := range node.children {
			if err := e.evalNode(rec, child, st, vpW, vpH); err != nil {
				return err
			}
		}
	case node.tag == "svg":
		return e.evalNestedSVG(rec, node, st, vpW, vpH)
	case node.tag == "use":
		return e.evalUse(rec, node, st, vpW, vpH)
	case node.tag == "image":
		if visible {
			return e.evalImage(rec, node, st, vpW, vpH)
		}
	case node.tag == "text":
		if visible {
			return e.evalText(rec, node, st, vpW, vpH)
		}
	case node.tag == "foreignobject":
		if visible {
			return e.evalForeignObject(rec, node, st.fontSize, vpW, vpH)
		}
	}
	return nil
}

// evalNestedSVG 求值嵌套<svg>元素的局部坐标定位、按overflow控制视口裁剪与viewBox缩放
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
	clipViewport := !strings.EqualFold(st.overflow, "visible")
	if clipViewport {
		var clipB gfxgo.PathBuilder
		clipB.AddRect(gfxgo.RectXYWH(x, y, w, h))
		rec.PushLayer(gfxgo.LayerSpec{Clip: clipB.Build(), ClipRule: gfxgo.FillNonZero})
	}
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
	if clipViewport {
		rec.PopLayer()
	}
	return err
}

// evalUse 求值<use>复用元素，支持<symbol>/<svg>视口适配、可选限额约束并自动打断循环引用
// 入参: rec 场景录制器, node use节点, st 当前样式, vpW 视口宽, vpH 视口高
// 返回: error 求值、限额或取消错误
func (e *evaluator) evalUse(rec *gfxgo.Recorder, node *svgNode, st computedStyle, vpW, vpH float64) error {
	e.steps++
	if e.opts.Limits.MaxEdges > 0 && int64(e.steps) > e.opts.Limits.MaxEdges {
		return gfxgo.ErrLimit
	}
	if e.opts.Limits.MaxLayers > 0 && e.depth >= e.opts.Limits.MaxLayers {
		return gfxgo.ErrLimit
	}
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
	e.depth++
	defer func() {
		e.depth--
	}()
	x, _ := parseLength(node.attrs["x"], vpW, st.fontSize, e.dpi)
	y, _ := parseLength(node.attrs["y"], vpH, st.fontSize, e.dpi)
	rec.Save()
	if x != 0 || y != 0 {
		rec.Concat(gfxgo.Translate(x, y))
	}
	var err error
	if target.tag == "symbol" || target.tag == "svg" {
		prevLen := len(e.chain)
		e.chain = append(e.chain, target)
		defer func() {
			e.chain = e.chain[:prevLen]
		}()
		targetStyle := e.resolveStyle(target, st, e.chain)
		if targetStyle.display == "none" || targetStyle.opacity <= 0 {
			rec.Restore()
			return nil
		}
		w, okW := parseLength(node.attrs["width"], vpW, st.fontSize, e.dpi)
		h, okH := parseLength(node.attrs["height"], vpH, st.fontSize, e.dpi)
		if !okW {
			w, okW = parseLength(target.attrs["width"], vpW, targetStyle.fontSize, e.dpi)
		}
		if !okH {
			h, okH = parseLength(target.attrs["height"], vpH, targetStyle.fontSize, e.dpi)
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
		if w <= 0 || h <= 0 {
			rec.Restore()
			return nil
		}
		if tr := strings.TrimSpace(targetStyle.transform); tr != "" {
			if m := parseTransform(tr); !m.IsIdentity() {
				rec.Concat(m)
			}
		}
		layerSpec, needLayer, emptyClip, lerr := e.buildNodeLayerSpec(targetStyle, gfxgo.RectXYWH(0, 0, w, h), vpW, vpH)
		if lerr != nil {
			rec.Restore()
			return lerr
		}
		if emptyClip {
			rec.Restore()
			return nil
		}
		if needLayer {
			rec.PushLayer(layerSpec)
		}
		clipViewport := !strings.EqualFold(targetStyle.overflow, "visible")
		if clipViewport {
			var cb gfxgo.PathBuilder
			cb.AddRect(gfxgo.RectXYWH(0, 0, w, h))
			rec.PushLayer(gfxgo.LayerSpec{Clip: cb.Build(), ClipRule: gfxgo.FillNonZero})
		}
		childW, childH := w, h
		if hasVB {
			rec.Concat(computeViewBoxMatrix(vb, gfxgo.RectXYWH(0, 0, w, h), target.attrs["preserveaspectratio"]))
			childW, childH = vb.Width(), vb.Height()
		}
		for _, child := range target.children {
			if err = e.evalNode(rec, child, targetStyle, childW, childH); err != nil {
				break
			}
		}
		if clipViewport {
			rec.PopLayer()
		}
		if needLayer {
			rec.PopLayer()
		}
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

// fatalImageErr 提取需向调用方透传的上下文取消或资源限额错误，忽略一般格式损坏错误
// 入参: err 底层解码错误
// 返回: error 致命错误或nil
func (e *evaluator) fatalImageErr(err error) error {
	if err == nil {
		return nil
	}
	if cerr := e.ctx.Err(); cerr != nil {
		return cerr
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, gfxgo.ErrLimit) {
		return err
	}
	return nil
}

// checkImageDims 在整图分配前校验尺寸乘法不溢出并按可选DecodeOptions.Limits校验像素与内存上限
// 入参: w 图像宽度, h 图像高度, bytesPerPixel 单像素字节数
// 返回: error 超限时返回gfxgo.ErrLimit
func (e *evaluator) checkImageDims(w, h int, bytesPerPixel int64) error {
	if w <= 0 || h <= 0 {
		return nil
	}
	if int64(w) > math.MaxInt64/int64(h) {
		return gfxgo.ErrLimit
	}
	pixels := int64(w) * int64(h)
	if e.opts.Limits.MaxPixels > 0 && pixels > e.opts.Limits.MaxPixels {
		return gfxgo.ErrLimit
	}
	if bytesPerPixel <= 0 {
		bytesPerPixel = 4
	}
	if e.opts.Limits.MaxMemoryBytes > 0 && pixels > e.opts.Limits.MaxMemoryBytes/bytesPerPixel {
		return gfxgo.ErrLimit
	}
	return nil
}

// loadImageSurface 优先按href缓存并解码内联data URI图像，整图分配前校验像素与内存上限并传播取消与限额错误
// 入参: href 图像引用地址
// 返回: *gfxgo.Surface 图像表面, error 限额、取消或回调错误
func (e *evaluator) loadImageSurface(href string) (*gfxgo.Surface, error) {
	if err := e.ctx.Err(); err != nil {
		return nil, err
	}
	if e.imageCache != nil {
		if surf, ok := e.imageCache[href]; ok {
			return surf, nil
		}
	}
	cachePut := func(surf *gfxgo.Surface) {
		if e.imageCache == nil {
			e.imageCache = make(map[string]*gfxgo.Surface)
		}
		e.imageCache[href] = surf
	}
	if len(href) >= 5 && strings.EqualFold(href[:5], "data:") {
		comma := strings.IndexByte(href, ',')
		if comma < 0 {
			cachePut(nil)
			return nil, nil
		}
		meta := strings.ToLower(href[5:comma])
		payload := href[comma+1:]
		var data []byte
		if strings.Contains(meta, ";base64") {
			cleaned := payload
			if strings.ContainsAny(payload, " \t") {
				cleaned = strings.Map(func(r rune) rune {
					if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
						return -1
					}
					return r
				}, payload)
			}
			decoded, err := base64.StdEncoding.DecodeString(cleaned)
			if err != nil {
				decoded, err = base64.RawStdEncoding.DecodeString(cleaned)
				if err != nil {
					cachePut(nil)
					return nil, nil
				}
			}
			data = decoded
		} else {
			unescaped, err := url.PathUnescape(payload)
			if err != nil {
				cachePut(nil)
				return nil, nil
			}
			data = []byte(unescaped)
		}
		if err := e.ctx.Err(); err != nil {
			return nil, err
		}
		cfg, _, cfgErr := image.DecodeConfig(bytes.NewReader(data))
		if cfgErr != nil {
			cachePut(nil)
			return nil, nil
		}
		bpp := int64(4)
		if cfg.ColorModel == color.RGBA64Model || cfg.ColorModel == color.NRGBA64Model {
			bpp = 8
		}
		if err := e.checkImageDims(cfg.Width, cfg.Height, bpp); err != nil {
			return nil, err
		}
		var surf *gfxgo.Surface
		var err error
		if len(data) >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G' && data[4] == 0x0d && data[5] == 0x0a && data[6] == 0x1a && data[7] == 0x0a {
			surf, err = gfxgo.DecodePNGToSurfaceContext(e.ctx, data)
		} else if len(data) >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF {
			surf, err = gfxgo.DecodeJPEGToSurfaceContext(e.ctx, data, gfxgo.JPEGDecodeOptions{})
		} else {
			var img image.Image
			img, _, err = image.Decode(bytes.NewReader(data))
			if err == nil {
				surf, err = gfxgo.SurfaceFromImageContext(e.ctx, img, gfxgo.SRGB())
			}
		}
		if err != nil {
			if ferr := e.fatalImageErr(err); ferr != nil {
				return nil, ferr
			}
			cachePut(nil)
			return nil, nil
		}
		cachePut(surf)
		return surf, nil
	}
	if e.opts.ResolveImage != nil {
		surf, err := e.opts.ResolveImage(e.ctx, href)
		if err != nil {
			return nil, err
		}
		cachePut(surf)
		return surf, nil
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
		hasRX = hasRX && rx >= 0
		hasRY = hasRY && ry >= 0
		if !hasRX {
			rx = 0
		}
		if !hasRY {
			ry = 0
		}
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
			if nums, okDash := parseDashArray(dash, vpDiag, st.fontSize, e.dpi); okDash {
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

// parseColorInterpolation 从渐变继承链按表现属性、匹配CSS规则与内联样式解析color-interpolation插值空间
// 入参: chain 渐变节点链
// 返回: gfxgo.GradientInterpolation 渐变插值空间
func (e *evaluator) parseColorInterpolation(chain []*svgNode) gfxgo.GradientInterpolation {
	var chainBuf [16]*svgNode
	for _, n := range chain {
		val := n.attrs["color-interpolation"]
		var matched []matchedRule
		hasImportantRule := false
		if len(e.doc.rules) > 0 {
			matched = e.matchCSSRules(n, buildNodeChain(chainBuf[:0], n))
			for _, mr := range matched {
				if v, ok := mr.decls["color-interpolation"]; ok {
					val = v
				}
				if len(mr.important) > 0 {
					hasImportantRule = true
				}
			}
		}
		if v, ok := n.inline["color-interpolation"]; ok {
			val = v
		}
		if hasImportantRule {
			for _, mr := range matched {
				if v, ok := mr.important["color-interpolation"]; ok {
					val = v
				}
			}
		}
		if v, ok := n.inlineImportant["color-interpolation"]; ok {
			val = v
		}
		if interp, ok := parseColorInterpValue(val); ok {
			return interp
		}
	}
	return gfxgo.GradientInterpSRGB
}

// resolveGradientStops 从渐变继承链提取规范化色标序列并应用画刷透明度
// 入参: chain 渐变节点继承链, opacity 画刷透明度, curColor 当前color
// 返回: []gfxgo.ColorStop 色标序列
func (e *evaluator) resolveGradientStops(chain []*svgNode, opacity float32, curColor gfxgo.Color) []gfxgo.ColorStop {
	var stopNodes []*svgNode
	for _, n := range chain {
		for _, ch := range n.children {
			if ch.tag == "stop" {
				stopNodes = append(stopNodes, ch)
			}
		}
		if len(stopNodes) > 0 {
			break
		}
	}
	if len(stopNodes) == 0 {
		return nil
	}
	stops := make([]gfxgo.ColorStop, 0, len(stopNodes))
	lastOff := 0.0
	var chainBuf [16]*svgNode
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
		var matched []matchedRule
		hasImportantRule := false
		if len(e.doc.rules) > 0 {
			matched = e.matchCSSRules(sn, buildNodeChain(chainBuf[:0], sn))
			for _, mr := range matched {
				if v, ok := mr.decls["stop-color"]; ok {
					colStr = v
				}
				if v, ok := mr.decls["stop-opacity"]; ok {
					opStr = v
				}
				if len(mr.important) > 0 {
					hasImportantRule = true
				}
			}
		}
		if v, ok := sn.inline["stop-color"]; ok {
			colStr = v
		}
		if v, ok := sn.inline["stop-opacity"]; ok {
			opStr = v
		}
		if hasImportantRule {
			for _, mr := range matched {
				if v, ok := mr.important["stop-color"]; ok {
					colStr = v
				}
				if v, ok := mr.important["stop-opacity"]; ok {
					opStr = v
				}
			}
		}
		if v, ok := sn.inlineImportant["stop-color"]; ok {
			colStr = v
		}
		if v, ok := sn.inlineImportant["stop-opacity"]; ok {
			opStr = v
		}
		col := gfxgo.Black
		if colStr != "" {
			if parsed, ok := parseColor(colStr, curColor); ok {
				col = parsed
			}
		}
		stopOp := float32(1)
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
	paint.Gradient.Interp = e.parseColorInterpolation(chain)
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
	paint.Gradient.Interp = e.parseColorInterpolation(chain)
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

// resolvePattern 解析<pattern>平铺底纹及其href继承链为gfxgo.PaintPattern
// 入参: node pattern节点, opacity 透明度, curColor 当前color, bbox 元素包围盒, vpW 视口宽, vpH 视口高
// 返回: gfxgo.Paint 底纹着色器, bool 是否有效, error 求值错误
func (e *evaluator) resolvePattern(node *svgNode, opacity float32, curColor gfxgo.Color, bbox gfxgo.Rect, vpW, vpH float64) (gfxgo.Paint, bool, error) {
	if e.opts.Limits.MaxLayers > 0 && e.depth >= e.opts.Limits.MaxLayers {
		return gfxgo.Paint{}, false, gfxgo.ErrLimit
	}
	if node.id != "" && e.activeIDs[node.id] {
		return gfxgo.Paint{}, false, nil
	}
	if node.id != "" {
		e.activeIDs[node.id] = true
		defer delete(e.activeIDs, node.id)
	}
	e.depth++
	defer func() {
		e.depth--
	}()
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

// resolveClipPath 解析<clipPath>定义及其嵌套裁剪，区分引用无效与有效但空裁剪并采用分治归并消除O(K^2)
// 入参: id clipPath定义ID, bbox 目标元素包围盒, vpW 视口宽, vpH 视口高
// 返回: gfxgo.Path 裁剪路径, gfxgo.FillRule 裁剪填充规则, clipResolveStatus 解析状态, error 限额或取消错误
func (e *evaluator) resolveClipPath(id string, bbox gfxgo.Rect, vpW, vpH float64) (gfxgo.Path, gfxgo.FillRule, clipResolveStatus, error) {
	e.steps++
	if e.opts.Limits.MaxEdges > 0 && int64(e.steps) > e.opts.Limits.MaxEdges {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusInvalid, gfxgo.ErrLimit
	}
	if e.opts.Limits.MaxLayers > 0 && e.depth >= e.opts.Limits.MaxLayers {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusInvalid, gfxgo.ErrLimit
	}
	if e.activeIDs[id] {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusInvalid, nil
	}
	node := e.doc.defs[id]
	if node == nil || node.tag != "clippath" {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusInvalid, nil
	}
	e.activeIDs[id] = true
	defer delete(e.activeIDs, id)
	e.depth++
	defer func() {
		e.depth--
	}()
	savedChain := e.chain
	e.chain = buildNodeChain(nil, node)
	cpStyle := e.resolveStyle(node, defaultStyle(gfxgo.Black), e.chain)
	defer func() {
		e.chain = savedChain
	}()
	if cpStyle.display == "none" {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusEmpty, nil
	}
	objBox := strings.EqualFold(strings.TrimSpace(node.attrs["clippathunits"]), "objectBoundingBox")
	if objBox && bbox.Empty() {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusEmpty, nil
	}
	cW, cH := vpW, vpH
	if objBox {
		cW, cH = 1, 1
	}
	var items []clipShapeItem
	if err := e.collectClipShapes(&items, node, cpStyle, gfxgo.Identity(), cW, cH); err != nil {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusInvalid, err
	}
	if len(items) == 0 {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusEmpty, nil
	}
	postMat := gfxgo.Identity()
	if objBox {
		postMat = gfxgo.Translate(bbox.Min.X, bbox.Min.Y).Mul(gfxgo.Scale(bbox.Width(), bbox.Height()))
	}
	if tr := strings.TrimSpace(cpStyle.transform); tr != "" {
		postMat = parseTransform(tr).Mul(postMat)
	}
	var path gfxgo.Path
	rule := gfxgo.FillNonZero
	if len(items) == 1 {
		path = items[0].path
		if !postMat.IsIdentity() {
			path = path.Transform(postMat)
		}
		rule = items[0].rule
	} else {
		paths := make([]gfxgo.Path, 0, len(items))
		for _, it := range items {
			p := it.path
			if !postMat.IsIdentity() {
				p = p.Transform(postMat)
			}
			if p.Empty() {
				continue
			}
			if it.rule == gfxgo.FillEvenOdd {
				if simp, err := gfxgo.Simplify(p, gfxgo.FillEvenOdd, 0.05); err == nil && !simp.Empty() {
					p = simp
				}
			}
			paths = append(paths, p)
		}
		if len(paths) == 0 {
			return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusEmpty, nil
		}
		for len(paths) > 1 {
			if err := e.ctx.Err(); err != nil {
				return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusInvalid, err
			}
			nextLen := 0
			for i := 0; i < len(paths); i += 2 {
				if i+1 >= len(paths) {
					paths[nextLen] = paths[i]
					nextLen++
					continue
				}
				if uni, err := gfxgo.Combine(paths[i], paths[i+1], gfxgo.BoolUnion, 0.05); err == nil && !uni.Empty() {
					paths[nextLen] = uni
				} else {
					var pb gfxgo.PathBuilder
					pb.AddPath(paths[i], gfxgo.Identity())
					pb.AddPath(paths[i+1], gfxgo.Identity())
					paths[nextLen] = pb.Build()
				}
				nextLen++
			}
			paths = paths[:nextLen]
		}
		path = paths[0]
	}
	if path.Empty() {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusEmpty, nil
	}
	if cpStyle.clipPath != "" {
		outer, outerRule, outerStatus, err := e.resolveClipPath(cpStyle.clipPath, bbox, vpW, vpH)
		if err != nil {
			return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusInvalid, err
		}
		if outerStatus == clipStatusEmpty {
			return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusEmpty, nil
		}
		if outerStatus == clipStatusValid && !outer.Empty() {
			left := path
			if rule == gfxgo.FillEvenOdd {
				if simp, err := gfxgo.Simplify(left, gfxgo.FillEvenOdd, 0.05); err == nil && !simp.Empty() {
					left = simp
				}
			}
			right := outer
			if outerRule == gfxgo.FillEvenOdd {
				if simp, err := gfxgo.Simplify(right, gfxgo.FillEvenOdd, 0.05); err == nil && !simp.Empty() {
					right = simp
				}
			}
			if inter, err := gfxgo.Combine(left, right, gfxgo.BoolIntersect, 0.05); err == nil {
				path = inter
				rule = gfxgo.FillNonZero
			}
		}
	}
	if path.Empty() {
		return gfxgo.Path{}, gfxgo.FillNonZero, clipStatusEmpty, nil
	}
	return path, rule, clipStatusValid, nil
}

// collectClipShapes 递归收集<clipPath>内全部可见基础图元与<use>引用路径，过滤display=none与visibility隐藏并受步数与取消约束
// 入参: items 输出裁剪形状切片指针, parent 容器节点, parentStyle 父样式, mat 累计矩阵, vpW 视口宽, vpH 视口高
// 返回: error 限额或取消错误
func (e *evaluator) collectClipShapes(items *[]clipShapeItem, parent *svgNode, parentStyle computedStyle, mat gfxgo.Matrix, vpW, vpH float64) error {
	for _, ch := range parent.children {
		e.steps++
		if e.opts.Limits.MaxEdges > 0 && int64(e.steps) > e.opts.Limits.MaxEdges {
			return gfxgo.ErrLimit
		}
		if e.steps&127 == 0 {
			if err := e.ctx.Err(); err != nil {
				return err
			}
		}
		if ch.tag == "#text" {
			continue
		}
		prevLen := len(e.chain)
		e.chain = append(e.chain, ch)
		chStyle := e.resolveStyle(ch, parentStyle, e.chain)
		if chStyle.display == "none" {
			e.chain = e.chain[:prevLen]
			continue
		}
		m := mat
		if tr := strings.TrimSpace(chStyle.transform); tr != "" {
			m = m.Mul(parseTransform(tr))
		}
		if ch.tag == "use" {
			ref := strings.TrimPrefix(strings.TrimSpace(ch.attrs["href"]), "#")
			if ref != "" && !e.activeIDs[ref] {
				if target := e.doc.defs[ref]; target != nil {
					e.activeIDs[ref] = true
					um := m
					ux, _ := parseLength(ch.attrs["x"], vpW, chStyle.fontSize, e.dpi)
					uy, _ := parseLength(ch.attrs["y"], vpH, chStyle.fontSize, e.dpi)
					if ux != 0 || uy != 0 {
						um = um.Mul(gfxgo.Translate(ux, uy))
					}
					e.chain = append(e.chain, target)
					tStyle := e.resolveStyle(target, chStyle, e.chain)
					if tStyle.display != "none" && tStyle.visibility != "hidden" && tStyle.visibility != "collapse" {
						if ttr := strings.TrimSpace(tStyle.transform); ttr != "" {
							um = um.Mul(parseTransform(ttr))
						}
						if p, ok := e.buildShapePath(target, tStyle.fontSize, vpW, vpH); ok && !p.Empty() {
							*items = append(*items, clipShapeItem{path: p.Transform(um), rule: tStyle.clipRule})
						}
					}
					delete(e.activeIDs, ref)
				}
			}
			e.chain = e.chain[:prevLen]
			continue
		}
		if chStyle.visibility == "hidden" || chStyle.visibility == "collapse" {
			e.chain = e.chain[:prevLen]
			continue
		}
		if p, ok := e.buildShapePath(ch, chStyle.fontSize, vpW, vpH); ok && !p.Empty() {
			*items = append(*items, clipShapeItem{path: p.Transform(m), rule: chStyle.clipRule})
		}
		e.chain = e.chain[:prevLen]
	}
	return nil
}

// resolveSoftMask 解析<mask>定义（含maskUnits范围裁剪、maskContentUnits及alpha/luminance模式）为gfxgo.SoftMask
// 入参: id mask定义ID, bbox 目标元素包围盒, vpW 视口宽, vpH 视口高
// 返回: *gfxgo.SoftMask 软蒙版配置, error 求值、限额或取消错误
func (e *evaluator) resolveSoftMask(id string, bbox gfxgo.Rect, vpW, vpH float64) (*gfxgo.SoftMask, error) {
	if e.opts.Limits.MaxLayers > 0 && e.depth >= e.opts.Limits.MaxLayers {
		return nil, gfxgo.ErrLimit
	}
	if e.activeIDs[id] {
		return nil, nil
	}
	node := e.doc.defs[id]
	if node == nil || node.tag != "mask" {
		return nil, nil
	}
	e.activeIDs[id] = true
	defer delete(e.activeIDs, id)
	e.depth++
	defer func() {
		e.depth--
	}()
	savedChain := e.chain
	e.chain = buildNodeChain(nil, node)
	st := e.resolveStyle(node, defaultStyle(gfxgo.Black), e.chain)
	mode := gfxgo.MaskLuminosity
	if st.maskType == "alpha" {
		mode = gfxgo.MaskAlpha
	}
	maskUserSpace := strings.EqualFold(strings.TrimSpace(node.attrs["maskunits"]), "userSpaceOnUse")
	var clipRect gfxgo.Rect
	hasClipRect := false
	emptyMask := false
	if maskUserSpace {
		mx, hasX := parseLength(node.attrs["x"], vpW, st.fontSize, e.dpi)
		if !hasX {
			mx = -0.1 * vpW
		}
		my, hasY := parseLength(node.attrs["y"], vpH, st.fontSize, e.dpi)
		if !hasY {
			my = -0.1 * vpH
		}
		mw, hasW := parseLength(node.attrs["width"], vpW, st.fontSize, e.dpi)
		if !hasW {
			mw = 1.2 * vpW
		}
		mh, hasH := parseLength(node.attrs["height"], vpH, st.fontSize, e.dpi)
		if !hasH {
			mh = 1.2 * vpH
		}
		if mw <= 0 || mh <= 0 {
			emptyMask = true
		} else {
			clipRect = gfxgo.RectXYWH(mx, my, mw, mh)
			hasClipRect = true
		}
	} else if bbox.Empty() {
		emptyMask = true
	} else {
		mx, hasX := parseLength(node.attrs["x"], 1, st.fontSize, e.dpi)
		if !hasX {
			mx = -0.1
		}
		my, hasY := parseLength(node.attrs["y"], 1, st.fontSize, e.dpi)
		if !hasY {
			my = -0.1
		}
		mw, hasW := parseLength(node.attrs["width"], 1, st.fontSize, e.dpi)
		if !hasW {
			mw = 1.2
		}
		mh, hasH := parseLength(node.attrs["height"], 1, st.fontSize, e.dpi)
		if !hasH {
			mh = 1.2
		}
		if mw <= 0 || mh <= 0 {
			emptyMask = true
		} else {
			clipRect = gfxgo.RectXYWH(bbox.Min.X+mx*bbox.Width(), bbox.Min.Y+my*bbox.Height(), mw*bbox.Width(), mh*bbox.Height())
			hasClipRect = true
		}
	}
	subRec := gfxgo.NewRecorder()
	if emptyMask {
		e.chain = savedChain
		return &gfxgo.SoftMask{
			Scene:  subRec.Finish(),
			Mode:   mode,
			Matrix: gfxgo.Identity(),
		}, nil
	}
	if hasClipRect {
		var cb gfxgo.PathBuilder
		cb.AddRect(clipRect)
		subRec.PushLayer(gfxgo.LayerSpec{Clip: cb.Build(), ClipRule: gfxgo.FillNonZero})
	}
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
	if hasClipRect {
		subRec.PopLayer()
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
