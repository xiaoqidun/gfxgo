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
	"context"
	"maps"
	"slices"
	"sync"
)

// 场景指令操作码枚举
const (
	opFill sceneOp = iota
	opStroke
	opDrawImage
	opDrawMask
	opDrawScene
	opPushLayer
	opPopLayer
	opPushTag
	opPopTag
	opDrawGlyphRun
)

// recorderPool 复用内部临时场景录制器及其中间临时切片
var recorderPool = sync.Pool{
	New: func() any {
		return &Recorder{curMat: Identity()}
	},
}

// sceneOp 定义SoA紧凑场景指令集操作码
type sceneOp uint8

// Tag 为导出器（如SVG对象分组）提供语义标签与属性，光栅后端零开销跳过
type Tag struct {
	Name  string
	ID    string
	Attrs map[string]string
}

// Target 定义统一的场景消费后端接口（光栅引擎、SVG导出器及扩展GPU后端均实现此接口），实现方必须将传入的path、style、paint、surface、sub、spec及tag内引用视为只读视图且禁止原地修改
type Target interface {
	Fill(path Path, rule FillRule, matrix Matrix, paint Paint) error
	Stroke(path Path, style StrokeStyle, matrix Matrix, paint Paint) error
	DrawImage(surface *Surface, dst Rect, matrix Matrix, filter FilterMode, opacity float32) error
	DrawMask(mask *Surface, dst Rect, matrix Matrix, filter FilterMode, paint Paint) error
	DrawScene(sub *Scene, matrix Matrix, opacity float32) error
	PushLayer(spec LayerSpec, matrix Matrix) error
	PopLayer() error
	PushTag(tag Tag) error
	PopTag() error
}

// fillCmd 保存单条填充指令的扁平索引参数
type fillCmd struct {
	pathIdx  int
	paintIdx int
	matIdx   int
	rule     FillRule
}

// strokeCmd 保存单条描边指令的扁平索引参数
type strokeCmd struct {
	pathIdx   int
	strokeIdx int
	paintIdx  int
	matIdx    int
}

// imageCmd 保存单条图像或掩码绘制指令参数
type imageCmd struct {
	surfIdx  int
	paintIdx int
	matIdx   int
	dst      Rect
	filter   FilterMode
	opacity  float32
}

// subSceneCmd 保存嵌套子场景复用指令参数
type subSceneCmd struct {
	sceneIdx int
	matIdx   int
	opacity  float32
}

// layerCmd 保存入栈图层参数与矩阵索引
type layerCmd struct {
	layerIdx int
	matIdx   int
}

// glyphRunCmd 保存单条定位字形序列指令的扁平索引参数
type glyphRunCmd struct {
	runIdx   int
	paintIdx int
	matIdx   int
}

// glyphRunSpan 记录字形序列在扁平glyphItems Arena中的切片起止区间，start<0表示零拷贝外部切片
type glyphRunSpan struct {
	start int
	end   int
}

// pathArenaSpan 记录PathBuilder直录路径在扁平Arena中的索引与切片起止区间
type pathArenaSpan struct {
	pathIdx  int
	arenaIdx int
	vStart   int
	vEnd     int
	pStart   int
	pEnd     int
	wStart   int
	wEnd     int
}

// layerPtrFixup 记录图层可选指针在录制器扁平Arena中的下标以便Finish统一绑定
type layerPtrFixup struct {
	layerIdx int
	opIdx    int32
	bndIdx   int32
	maskIdx  int32
}

// Scene 表示不可变、并发只读安全的SoA紧凑二维显示列表（Display List），面向多核CPU与GPU复用
type Scene struct {
	id        uint64
	bounds    Rect
	ops       []sceneOp
	opIndex   []int
	matrices  []Matrix
	paths     []Path
	paints    []Paint
	strokes   []StrokeStyle
	surfaces  []*Surface
	layers    []LayerSpec
	tags      []Tag
	subScenes []*Scene
	glyphRuns []GlyphRun
	fills     []fillCmd
	strokeOps []strokeCmd
	images    []imageCmd
	subCmds   []subSceneCmd
	layerCmds []layerCmd
	glyphCmds []glyphRunCmd
}

// Recorder 录制二维绘图命令并冻结为不可变Scene，零值可用且支持变换栈、图层栈、扁平路径与字形Arena及Reset复用
type Recorder struct {
	matStack       []Matrix
	curMat         Matrix
	layerDepth     int
	tagDepth       int
	ops            []sceneOp
	opIndex        []int
	matrices       []Matrix
	paths          []Path
	pathArena      []pathData
	pathVerbs      []Verb
	pathPoints     []Point
	pathWeights    []float64
	pathSpans      []pathArenaSpan
	paints         []Paint
	strokes        []StrokeStyle
	surfaces       []*Surface
	layers         []LayerSpec
	layerOpacities []float32
	layerBounds    []Rect
	layerMasks     []SoftMask
	layerFixups    []layerPtrFixup
	tags           []Tag
	subScenes      []*Scene
	glyphItems     []GlyphItem
	glyphSpans     []glyphRunSpan
	glyphRuns      []GlyphRun
	glyphBoxCache  map[uint32]Rect
	fills          []fillCmd
	strokeOps      []strokeCmd
	images         []imageCmd
	subCmds        []subSceneCmd
	layerCmds      []layerCmd
	glyphCmds      []glyphRunCmd
	bounds         Rect
	hasBounds      bool
}

// NewRecorder 创建单位矩阵初始化的场景录制器
// 返回: *Recorder 录制器
func NewRecorder() *Recorder {
	return &Recorder{curMat: Identity()}
}

// acquireRecorder 从内部对象池借用并初始化临时场景录制器
// 返回: *Recorder 临时场景录制器
func acquireRecorder() *Recorder {
	r := recorderPool.Get().(*Recorder)
	r.curMat = Identity()
	return r
}

// releaseRecorder 清理并按容量上限归还内部临时场景录制器
// 入参: r 临时场景录制器
func releaseRecorder(r *Recorder) {
	if r == nil {
		return
	}
	r.Reset()
	if cap(r.matStack) > 64 {
		r.matStack = nil
	}
	if cap(r.glyphSpans) > 256 {
		r.glyphSpans = nil
	}
	if cap(r.pathSpans) > 256 {
		r.pathSpans = nil
	}
	if cap(r.layerFixups) > 256 {
		r.layerFixups = nil
	}
	if len(r.glyphBoxCache) > 256 {
		r.glyphBoxCache = nil
	}
	recorderPool.Put(r)
}

// clonePaint 对Paint内嵌指针与切片做独立快照并规范化渐变色标顺序
// 入参: p 源着色器
// 返回: Paint 不可变着色器快照
func clonePaint(p Paint) Paint {
	switch p.Kind {
	case PaintLinear, PaintRadial, PaintSweep:
		if p.Gradient != nil {
			g := *p.Gradient
			g.Stops = cloneSortedStops(g.Stops)
			g.Background = cloneColorPtr(g.Background)
			g.Matrix = normalizeMatrix(g.Matrix)
			p.Gradient = &g
		}
	case PaintMesh:
		if p.Mesh != nil {
			m := *p.Mesh
			m.Triangles = slices.Clone(m.Triangles)
			m.Patches = slices.Clone(m.Patches)
			m.Background = cloneColorPtr(m.Background)
			m.Matrix = normalizeMatrix(m.Matrix)
			p.Mesh = &m
		}
	case PaintPattern:
		if p.Pattern != nil {
			pat := *p.Pattern
			pat.Matrix = normalizeMatrix(pat.Matrix)
			p.Pattern = &pat
		}
	case PaintImage:
		if p.Image != nil {
			img := *p.Image
			img.Matrix = normalizeMatrix(img.Matrix)
			p.Image = &img
		}
	case PaintShader:
		if p.Shader != nil {
			sh := *p.Shader
			sh.Matrix = normalizeMatrix(sh.Matrix)
			p.Shader = &sh
		}
	}
	return p
}

// cloneStrokeStyle 复制描边样式的可变虚线切片与可选指针字段
// 入参: s 源描边样式
// 返回: StrokeStyle 独立副本
func cloneStrokeStyle(s StrokeStyle) StrokeStyle {
	s.Dashes = slices.Clone(s.Dashes)
	if s.MiterLimit != nil {
		s.MiterLimit = new(*s.MiterLimit)
	}
	if s.StartCap != nil {
		s.StartCap = new(*s.StartCap)
	}
	if s.EndCap != nil {
		s.EndCap = new(*s.EndCap)
	}
	if s.DashCap != nil {
		s.DashCap = new(*s.DashCap)
	}
	return s
}

// cloneTag 复制语义标签的属性映射
// 入参: tag 源语义标签
// 返回: Tag 独立副本
func cloneTag(tag Tag) Tag {
	tag.Attrs = maps.Clone(tag.Attrs)
	return tag
}

// Reset 重置录制器状态并清空引用元素以保留底层切片容量供再次录制复用
func (r *Recorder) Reset() {
	r.matStack = r.matStack[:0]
	r.curMat = Identity()
	r.layerDepth = 0
	r.tagDepth = 0
	r.ops = r.ops[:0]
	r.opIndex = r.opIndex[:0]
	r.matrices = r.matrices[:0]
	clear(r.paths)
	r.paths = r.paths[:0]
	clear(r.pathArena)
	r.pathArena = r.pathArena[:0]
	r.pathVerbs = r.pathVerbs[:0]
	r.pathPoints = r.pathPoints[:0]
	r.pathWeights = r.pathWeights[:0]
	r.pathSpans = r.pathSpans[:0]
	clear(r.paints)
	r.paints = r.paints[:0]
	clear(r.strokes)
	r.strokes = r.strokes[:0]
	clear(r.surfaces)
	r.surfaces = r.surfaces[:0]
	clear(r.layers)
	r.layers = r.layers[:0]
	r.layerOpacities = r.layerOpacities[:0]
	r.layerBounds = r.layerBounds[:0]
	clear(r.layerMasks)
	r.layerMasks = r.layerMasks[:0]
	r.layerFixups = r.layerFixups[:0]
	clear(r.tags)
	r.tags = r.tags[:0]
	clear(r.subScenes)
	r.subScenes = r.subScenes[:0]
	r.glyphItems = r.glyphItems[:0]
	r.glyphSpans = r.glyphSpans[:0]
	clear(r.glyphRuns)
	r.glyphRuns = r.glyphRuns[:0]
	if r.glyphBoxCache != nil {
		clear(r.glyphBoxCache)
	}
	r.fills = r.fills[:0]
	r.strokeOps = r.strokeOps[:0]
	r.images = r.images[:0]
	r.subCmds = r.subCmds[:0]
	r.layerCmds = r.layerCmds[:0]
	r.glyphCmds = r.glyphCmds[:0]
	r.bounds = Rect{}
	r.hasBounds = false
}

// Save 保存当前变换矩阵到栈顶
func (r *Recorder) Save() {
	r.matStack = append(r.matStack, r.curMatrix())
}

// Restore 从栈顶恢复先前保存的变换矩阵
func (r *Recorder) Restore() {
	if len(r.matStack) == 0 {
		r.curMat = Identity()
		return
	}
	r.curMat = r.matStack[len(r.matStack)-1]
	r.matStack = r.matStack[:len(r.matStack)-1]
}

// SetMatrix 直接替换当前变换矩阵
// 入参: m 新矩阵
func (r *Recorder) SetMatrix(m Matrix) {
	r.curMat = normalizeMatrix(m)
}

// Concat 右乘附加变换矩阵到当前矩阵
// 入参: m 附加矩阵
func (r *Recorder) Concat(m Matrix) {
	r.curMat = r.curMatrix().Mul(normalizeMatrix(m))
}

// Matrix 返回当前生效变换矩阵
// 返回: Matrix 当前矩阵
func (r *Recorder) Matrix() Matrix {
	return r.curMatrix()
}

// Fill 录制一条矢量路径填充指令
// 入参: path 路径, rule 填充规则, paint 着色器
func (r *Recorder) Fill(path Path, rule FillRule, paint Paint) {
	if path.Empty() {
		return
	}
	r.recordFill(r.addPath(path), path.Bounds(), rule, paint)
}

// FillBuilder 将PathBuilder中的路径数据扁平追加至内部Arena并录制填充指令，跳过单路径Build堆分配且隔离外部复用
// 入参: b 路径构造器, rule 填充规则, paint 着色器
func (r *Recorder) FillBuilder(b *PathBuilder, rule FillRule, paint Paint) {
	if b == nil || len(b.verbs) == 0 {
		return
	}
	pi, bounds := r.addPathBuilder(b)
	r.recordFill(pi, bounds, rule, paint)
}

// Stroke 录制一条矢量路径描边指令
// 入参: path 路径, style 描边样式, paint 着色器
func (r *Recorder) Stroke(path Path, style StrokeStyle, paint Paint) {
	if path.Empty() {
		return
	}
	r.recordStroke(r.addPath(path), path.Bounds(), style, paint)
}

// StrokeBuilder 将PathBuilder中的路径数据扁平追加至内部Arena并录制描边指令，跳过单路径Build堆分配且隔离外部复用
// 入参: b 路径构造器, style 描边样式, paint 着色器
func (r *Recorder) StrokeBuilder(b *PathBuilder, style StrokeStyle, paint Paint) {
	if b == nil || len(b.verbs) == 0 {
		return
	}
	pi, bounds := r.addPathBuilder(b)
	r.recordStroke(pi, bounds, style, paint)
}

// DrawImage 录制一条像素表面绘制指令
// 入参: surface 源像素表面, dst 局部目标矩形, filter 重采样模式, opacity 附加透明度
func (r *Recorder) DrawImage(surface *Surface, dst Rect, filter FilterMode, opacity float32) {
	if surface == nil || dst.Empty() || !(opacity > 0) {
		return
	}
	cur := r.curMatrix()
	mi := r.addMatrix(cur)
	si := len(r.surfaces)
	r.surfaces = append(r.surfaces, surface)
	idx := len(r.images)
	r.images = append(r.images, imageCmd{surfIdx: si, paintIdx: -1, matIdx: mi, dst: dst, filter: filter, opacity: clampUnit32(opacity)})
	r.appendOp(opDrawImage, idx)
	r.unionBounds(dst.Transform(cur))
}

// DrawMask 录制一条Alpha掩码染色绘制指令
// 入参: mask 掩码表面, dst 局部目标矩形, filter 重采样模式, paint 填充着色器
func (r *Recorder) DrawMask(mask *Surface, dst Rect, filter FilterMode, paint Paint) {
	if mask == nil || dst.Empty() {
		return
	}
	cur := r.curMatrix()
	mi := r.addMatrix(cur)
	si := len(r.surfaces)
	r.surfaces = append(r.surfaces, mask)
	pni := r.addPaint(paint)
	idx := len(r.images)
	r.images = append(r.images, imageCmd{surfIdx: si, paintIdx: pni, matIdx: mi, dst: dst, filter: filter, opacity: 1})
	r.appendOp(opDrawMask, idx)
	r.unionBounds(dst.Transform(cur))
}

// DrawGlyphRun 录制一条原生定位字形序列指令，将Glyphs追加至扁平Arena以消除逐次独立堆分配
// 入参: run 字形序列配置, paint 填充着色器
func (r *Recorder) DrawGlyphRun(run GlyphRun, paint Paint) {
	r.recordGlyphRun(run, paint, false)
}

// DrawGlyphRunOwned 零拷贝录制一条定位字形序列指令，直接接管调用方不再修改的run.Glyphs切片所有权
// 入参: run 字形序列配置, paint 填充着色器
func (r *Recorder) DrawGlyphRunOwned(run GlyphRun, paint Paint) {
	r.recordGlyphRun(run, paint, true)
}

// DrawScene 录制一条嵌套子Scene复用指令
// 入参: sub 不可变子场景, transform 局部变换矩阵, opacity 附加透明度
func (r *Recorder) DrawScene(sub *Scene, transform Matrix, opacity float32) {
	if sub == nil || sub.Empty() || !(opacity > 0) {
		return
	}
	m := r.curMatrix().Mul(normalizeMatrix(transform))
	mi := r.addMatrix(m)
	si := len(r.subScenes)
	r.subScenes = append(r.subScenes, sub)
	idx := len(r.subCmds)
	r.subCmds = append(r.subCmds, subSceneCmd{sceneIdx: si, matIdx: mi, opacity: clampUnit32(opacity)})
	r.appendOp(opDrawScene, idx)
	if !sub.bounds.Empty() {
		r.unionBounds(sub.bounds.Transform(m))
	}
}

// PushLayer 开启新的合成图层（裁剪、透明组、混合模式、软蒙版与滤镜）
// 入参: spec 图层配置
func (r *Recorder) PushLayer(spec LayerSpec) {
	mi := r.addMatrix(r.curMatrix())
	li := len(r.layers)
	fix := layerPtrFixup{layerIdx: li, opIdx: -1, bndIdx: -1, maskIdx: -1}
	if spec.Opacity != nil {
		fix.opIdx = int32(len(r.layerOpacities))
		r.layerOpacities = append(r.layerOpacities, *spec.Opacity)
		spec.Opacity = nil
	}
	if spec.Bounds != nil {
		fix.bndIdx = int32(len(r.layerBounds))
		r.layerBounds = append(r.layerBounds, *spec.Bounds)
		spec.Bounds = nil
	}
	if spec.Mask != nil {
		fix.maskIdx = int32(len(r.layerMasks))
		r.layerMasks = append(r.layerMasks, *spec.Mask)
		spec.Mask = nil
	}
	if fix.opIdx >= 0 || fix.bndIdx >= 0 || fix.maskIdx >= 0 {
		r.layerFixups = append(r.layerFixups, fix)
	}
	r.layers = append(r.layers, spec)
	idx := len(r.layerCmds)
	r.layerCmds = append(r.layerCmds, layerCmd{layerIdx: li, matIdx: mi})
	r.appendOp(opPushLayer, idx)
	r.layerDepth++
}

// PushClip 便捷开启仅包含矢量路径裁剪的轻量图层
// 入参: path 裁剪路径, rule 填充规则
func (r *Recorder) PushClip(path Path, rule FillRule) {
	r.PushLayer(LayerSpec{Clip: path, ClipRule: rule})
}

// PopLayer 关闭当前合成图层并合入父层
func (r *Recorder) PopLayer() {
	if r.layerDepth <= 0 {
		return
	}
	r.layerDepth--
	r.appendOp(opPopLayer, 0)
}

// PopClip 便捷关闭最近开启的矢量裁剪图层
func (r *Recorder) PopClip() {
	r.PopLayer()
}

// PushTag 推入语义标签节点（供SVG导出分组或元数据标记）
// 入参: tag 标签信息
func (r *Recorder) PushTag(tag Tag) {
	idx := len(r.tags)
	r.tags = append(r.tags, cloneTag(tag))
	r.appendOp(opPushTag, idx)
	r.tagDepth++
}

// PopTag 弹出最近推入的语义标签节点
func (r *Recorder) PopTag() {
	if r.tagDepth <= 0 {
		return
	}
	r.tagDepth--
	r.appendOp(opPopTag, 0)
}

// Finish 自动闭合未配对的层与标签并冻结当前录制内容为不可变并发只读Scene
// 返回: *Scene 不可变场景
func (r *Recorder) Finish() *Scene {
	for r.layerDepth > 0 {
		r.PopLayer()
	}
	for r.tagDepth > 0 {
		r.PopTag()
	}
	for _, sp := range r.pathSpans {
		pd := &r.pathArena[sp.arenaIdx]
		pd.verbs = r.pathVerbs[sp.vStart:sp.vEnd:sp.vEnd]
		pd.points = r.pathPoints[sp.pStart:sp.pEnd:sp.pEnd]
		if sp.wEnd > sp.wStart {
			pd.weights = r.pathWeights[sp.wStart:sp.wEnd:sp.wEnd]
		}
		r.paths[sp.pathIdx] = Path{data: pd}
	}
	for i, sp := range r.glyphSpans {
		if sp.start >= 0 {
			r.glyphRuns[i].Glyphs = r.glyphItems[sp.start:sp.end:sp.end]
		}
	}
	for _, fix := range r.layerFixups {
		ls := &r.layers[fix.layerIdx]
		if fix.opIdx >= 0 {
			ls.Opacity = &r.layerOpacities[fix.opIdx]
		}
		if fix.bndIdx >= 0 {
			ls.Bounds = &r.layerBounds[fix.bndIdx]
		}
		if fix.maskIdx >= 0 {
			ls.Mask = &r.layerMasks[fix.maskIdx]
		}
	}
	s := &Scene{
		id:        allocResourceID(),
		bounds:    r.bounds,
		ops:       r.ops,
		opIndex:   r.opIndex,
		matrices:  r.matrices,
		paths:     r.paths,
		paints:    r.paints,
		strokes:   r.strokes,
		surfaces:  r.surfaces,
		layers:    r.layers,
		tags:      r.tags,
		subScenes: r.subScenes,
		glyphRuns: r.glyphRuns,
		fills:     r.fills,
		strokeOps: r.strokeOps,
		images:    r.images,
		subCmds:   r.subCmds,
		layerCmds: r.layerCmds,
		glyphCmds: r.glyphCmds,
	}
	matStack := r.matStack[:0]
	glyphSpans := r.glyphSpans[:0]
	pathSpans := r.pathSpans[:0]
	layerFixups := r.layerFixups[:0]
	glyphBoxCache := r.glyphBoxCache
	if len(glyphBoxCache) > 256 {
		glyphBoxCache = nil
	} else if glyphBoxCache != nil {
		clear(glyphBoxCache)
	}
	*r = Recorder{curMat: Identity(), matStack: matStack, glyphSpans: glyphSpans, pathSpans: pathSpans, layerFixups: layerFixups, glyphBoxCache: glyphBoxCache}
	return s
}

// appendOp 向指令流追加单条操作码及索引，首次写入时预估初始容量减少高频小切片扩容
// 入参: op 场景操作码, idx 命令表索引
func (r *Recorder) appendOp(op sceneOp, idx int) {
	if cap(r.ops) == 0 {
		r.ops = make([]sceneOp, 0, 16)
		r.opIndex = make([]int, 0, 16)
	}
	r.ops = append(r.ops, op)
	r.opIndex = append(r.opIndex, idx)
}

// recordFill 录制已完成路径入池的填充指令并更新场景包围盒
// 入参: pi 路径索引, bounds 路径包围盒, rule 填充规则, paint 着色器
func (r *Recorder) recordFill(pi int, bounds Rect, rule FillRule, paint Paint) {
	cur := r.curMatrix()
	mi := r.addMatrix(cur)
	pni := r.addPaint(paint)
	idx := len(r.fills)
	r.fills = append(r.fills, fillCmd{pathIdx: pi, paintIdx: pni, matIdx: mi, rule: rule})
	r.appendOp(opFill, idx)
	r.unionBounds(bounds.Transform(cur))
}

// recordStroke 录制已完成路径入池的描边指令并更新场景保守包围盒
// 入参: pi 路径索引, bounds 路径包围盒, style 描边样式, paint 着色器
func (r *Recorder) recordStroke(pi int, bounds Rect, style StrokeStyle, paint Paint) {
	cur := r.curMatrix()
	cloned := cloneStrokeStyle(style)
	mi := r.addMatrix(cur)
	si := len(r.strokes)
	r.strokes = append(r.strokes, cloned)
	pni := r.addPaint(paint)
	idx := len(r.strokeOps)
	r.strokeOps = append(r.strokeOps, strokeCmd{pathIdx: pi, strokeIdx: si, paintIdx: pni, matIdx: mi})
	r.appendOp(opStroke, idx)
	w := cloned.Width
	if !(w > 1 && w-w == 0) {
		w = 1
	}
	pad := w * max(cloned.effectiveMiterLimit(), 1)
	if !cloned.PenMatrix.IsZero() && !cloned.PenMatrix.IsIdentity() {
		pad *= max(cloned.PenMatrix.MaxScale(), 1)
	}
	if bounds.Min.Finite() && bounds.Max.Finite() && bounds.Min.X <= bounds.Max.X && bounds.Min.Y <= bounds.Max.Y {
		expanded := Rect{
			Min: Point{X: bounds.Min.X - pad, Y: bounds.Min.Y - pad},
			Max: Point{X: bounds.Max.X + pad, Y: bounds.Max.Y + pad},
		}
		r.unionBounds(expanded.Transform(cur))
	}
}

// recordGlyphRun 执行字形序列指令的扁平Arena或零拷贝录制及保守包围盒更新
// 入参: run 字形序列配置, paint 填充着色器, owned 是否零拷贝接管run.Glyphs所有权
func (r *Recorder) recordGlyphRun(run GlyphRun, paint Paint, owned bool) {
	if len(run.Glyphs) == 0 {
		return
	}
	cur := r.curMatrix()
	run.FontMatrix = normalizeMatrix(run.FontMatrix)
	var span glyphRunSpan
	if owned {
		span = glyphRunSpan{start: -1}
	} else {
		start := len(r.glyphItems)
		r.glyphItems = append(r.glyphItems, run.Glyphs...)
		span = glyphRunSpan{start: start, end: len(r.glyphItems)}
		run.Glyphs = nil
	}
	mi := r.addMatrix(cur)
	ri := len(r.glyphRuns)
	r.glyphRuns = append(r.glyphRuns, run)
	r.glyphSpans = append(r.glyphSpans, span)
	pni := r.addPaint(paint)
	idx := len(r.glyphCmds)
	r.glyphCmds = append(r.glyphCmds, glyphRunCmd{runIdx: ri, paintIdx: pni, matIdx: mi})
	r.appendOp(opDrawGlyphRun, idx)
	if !run.Bounds.Empty() {
		r.unionBounds(run.Bounds.Transform(cur))
		return
	}
	if run.Outline == nil {
		return
	}
	glyphs := run.Glyphs
	if span.start >= 0 {
		glyphs = r.glyphItems[span.start:span.end]
	}
	glyphBoxCache := r.glyphBoxCache
	if glyphBoxCache == nil {
		glyphBoxCache = make(map[uint32]Rect, min(len(glyphs), 64))
		r.glyphBoxCache = glyphBoxCache
	} else {
		clear(glyphBoxCache)
	}
	for _, g := range glyphs {
		gb, ok := glyphBoxCache[g.GID]
		if !ok {
			if p, pok := run.Outline(g.GID); pok && !p.Empty() {
				gb = p.Bounds()
			}
			glyphBoxCache[g.GID] = gb
		}
		if !gb.Empty() {
			r.unionBounds(gb.Transform(cur.Mul(Translate(g.X, g.Y)).Mul(run.FontMatrix)))
		}
	}
}

// curMatrix 返回归一化后的当前录制变换矩阵，确保零值Recorder安全可用
// 返回: Matrix 当前矩阵
func (r *Recorder) curMatrix() Matrix {
	return normalizeMatrix(r.curMat)
}

// addMatrix 追加矩阵并返回索引，相邻相同时直接复用
// 入参: m 矩阵
// 返回: int 矩阵索引
func (r *Recorder) addMatrix(m Matrix) int {
	if n := len(r.matrices); n > 0 && r.matrices[n-1] == m {
		return n - 1
	}
	r.matrices = append(r.matrices, m)
	return len(r.matrices) - 1
}

// addPath 追加路径并返回索引
// 入参: p 路径
// 返回: int 路径索引
func (r *Recorder) addPath(p Path) int {
	r.paths = append(r.paths, p)
	return len(r.paths) - 1
}

// addPathBuilder 将PathBuilder的verbs、points与weights扁平拷入录制器Arena并计算包围盒，延迟至Finish绑定稳定切片视图
// 入参: b 路径构造器
// 返回: int 路径索引, Rect 路径精确包围盒
func (r *Recorder) addPathBuilder(b *PathBuilder) (int, Rect) {
	v0 := len(r.pathVerbs)
	r.pathVerbs = append(r.pathVerbs, b.verbs...)
	v1 := len(r.pathVerbs)
	p0 := len(r.pathPoints)
	r.pathPoints = append(r.pathPoints, b.points...)
	p1 := len(r.pathPoints)
	w0 := len(r.pathWeights)
	if len(b.weights) > 0 {
		r.pathWeights = append(r.pathWeights, b.weights...)
	}
	w1 := len(r.pathWeights)
	pd := pathData{
		id:      allocResourceID(),
		verbs:   r.pathVerbs[v0:v1:v1],
		points:  r.pathPoints[p0:p1:p1],
		weights: r.pathWeights[w0:w1:w1],
	}
	bounds := computePathBounds(&pd)
	pd.bounds = bounds
	pd.verbs = nil
	pd.points = nil
	pd.weights = nil
	ai := len(r.pathArena)
	r.pathArena = append(r.pathArena, pd)
	pi := len(r.paths)
	r.paths = append(r.paths, Path{})
	r.pathSpans = append(r.pathSpans, pathArenaSpan{
		pathIdx:  pi,
		arenaIdx: ai,
		vStart:   v0,
		vEnd:     v1,
		pStart:   p0,
		pEnd:     p1,
		wStart:   w0,
		wEnd:     w1,
	})
	return pi, bounds
}

// addPaint 快照复制着色器可变引用后追加并返回索引，PaintSolid相邻同色直接复用
// 入参: p 着色器
// 返回: int 着色器索引
func (r *Recorder) addPaint(p Paint) int {
	if p.Kind == PaintSolid {
		if n := len(r.paints); n > 0 && r.paints[n-1].Kind == PaintSolid && r.paints[n-1].Color == p.Color {
			return n - 1
		}
		r.paints = append(r.paints, p)
		return len(r.paints) - 1
	}
	r.paints = append(r.paints, clonePaint(p))
	return len(r.paints) - 1
}

// unionBounds 合并图元保守包围盒
// 入参: b 图元包围盒
func (r *Recorder) unionBounds(b Rect) {
	if b.Empty() {
		return
	}
	if !r.hasBounds {
		r.bounds = b
		r.hasBounds = true
		return
	}
	r.bounds = r.bounds.Union(b)
}

// ID 返回场景稳定唯一标识，供GPU后端缓存命令缓冲
// 返回: uint64 唯一标识
func (s *Scene) ID() uint64 {
	if s == nil {
		return 0
	}
	return s.id
}

// Empty 判断场景是否不包含任何绘制指令
// 返回: bool 是否为空
func (s *Scene) Empty() bool {
	return s == nil || len(s.ops) == 0
}

// Bounds 返回场景所有图元的保守轴对齐包围盒
// 返回: Rect 场景包围盒
func (s *Scene) Bounds() Rect {
	if s == nil {
		return Rect{}
	}
	return s.bounds
}

// OpCount 返回场景指令总条数
// 返回: int 指令条数
func (s *Scene) OpCount() int {
	if s == nil {
		return 0
	}
	return len(s.ops)
}

// Play 按录制顺序将不可变场景回放至任意Target后端，响应Context取消
// 入参: ctx 取消Context, target 消费后端
// 返回: error 回放或取消错误
func (s *Scene) Play(ctx context.Context, target Target) error {
	if s == nil || target == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	for i, op := range s.ops {
		if i&63 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		idx := s.opIndex[i]
		var err error
		switch op {
		case opFill:
			c := s.fills[idx]
			err = target.Fill(s.paths[c.pathIdx], c.rule, s.matrices[c.matIdx], s.paints[c.paintIdx])
		case opStroke:
			c := s.strokeOps[idx]
			err = target.Stroke(s.paths[c.pathIdx], s.strokes[c.strokeIdx], s.matrices[c.matIdx], s.paints[c.paintIdx])
		case opDrawImage:
			c := s.images[idx]
			err = target.DrawImage(s.surfaces[c.surfIdx], c.dst, s.matrices[c.matIdx], c.filter, c.opacity)
		case opDrawMask:
			c := s.images[idx]
			err = target.DrawMask(s.surfaces[c.surfIdx], c.dst, s.matrices[c.matIdx], c.filter, s.paints[c.paintIdx])
		case opDrawScene:
			c := s.subCmds[idx]
			err = target.DrawScene(s.subScenes[c.sceneIdx], s.matrices[c.matIdx], c.opacity)
		case opPushLayer:
			c := s.layerCmds[idx]
			err = target.PushLayer(s.layers[c.layerIdx], s.matrices[c.matIdx])
		case opPopLayer:
			err = target.PopLayer()
		case opPushTag:
			err = target.PushTag(s.tags[idx])
		case opPopTag:
			err = target.PopTag()
		case opDrawGlyphRun:
			c := s.glyphCmds[idx]
			run := s.glyphRuns[c.runIdx]
			mat := s.matrices[c.matIdx]
			paint := s.paints[c.paintIdx]
			if gt, ok := target.(GlyphRunTarget); ok {
				err = gt.DrawGlyphRun(run, mat, paint)
			} else if run.Outline != nil {
				for gi, g := range run.Glyphs {
					if gi&63 == 0 {
						if err = ctx.Err(); err != nil {
							break
						}
					}
					p, ok := run.Outline(g.GID)
					if !ok || p.Empty() {
						continue
					}
					tp := p.Transform(Translate(g.X, g.Y).Mul(run.FontMatrix))
					if err = target.Fill(tp, run.Rule, mat, paint); err != nil {
						break
					}
				}
			}
		}
		if err != nil {
			return err
		}
	}
	return nil
}
