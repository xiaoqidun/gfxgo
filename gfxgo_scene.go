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

import "context"

// sceneOp 定义SoA紧凑场景指令集操作码
type sceneOp uint8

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
)

// Tag 为导出器（如SVG对象分组）提供语义标签与属性，光栅后端零开销跳过
type Tag struct {
	Name  string
	ID    string
	Attrs map[string]string
}

// Target 定义统一的场景消费后端Interface（光栅引擎、SVG导出器及扩展GPU后端均实现此Interface）
type Target interface {
	Fill(path Path, rule FillRule, matrix Matrix, paint Paint) error
	Stroke(path Path, style StrokeStyle, matrix Matrix, paint Paint) error
	DrawImage(surface *Surface, dst Rect, matrix Matrix, filter FilterMode, opacity float32) error
	DrawMask(mask *Surface, dst Rect, matrix Matrix, paint Paint) error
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
	fills     []fillCmd
	strokeOps []strokeCmd
	images    []imageCmd
	subCmds   []subSceneCmd
	layerCmds []layerCmd
}

// Recorder 录制二维绘图命令并冻结为不可变Scene，支持变换栈与图层栈
type Recorder struct {
	matStack  []Matrix
	curMat    Matrix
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
	fills     []fillCmd
	strokeOps []strokeCmd
	images    []imageCmd
	subCmds   []subSceneCmd
	layerCmds []layerCmd
	bounds    Rect
	hasBounds bool
}

// NewRecorder 创建单位矩阵初始化的场景录制器
// 返回: *Recorder 录制器
func NewRecorder() *Recorder {
	return &Recorder{curMat: Identity()}
}

// Save 保存当前变换矩阵到栈顶
func (r *Recorder) Save() {
	r.matStack = append(r.matStack, r.curMat)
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
	r.curMat = r.curMat.Mul(normalizeMatrix(m))
}

// Matrix 返回当前生效变换矩阵
// 返回: Matrix 当前矩阵
func (r *Recorder) Matrix() Matrix {
	return r.curMat
}

// Fill 录制一条矢量路径填充指令
// 入参: path 路径, rule 填充规则, paint 着色器
func (r *Recorder) Fill(path Path, rule FillRule, paint Paint) {
	if path.Empty() {
		return
	}
	mi := r.addMatrix(r.curMat)
	pi := r.addPath(path)
	pni := r.addPaint(paint)
	idx := len(r.fills)
	r.fills = append(r.fills, fillCmd{pathIdx: pi, paintIdx: pni, matIdx: mi, rule: rule})
	r.ops = append(r.ops, opFill)
	r.opIndex = append(r.opIndex, idx)
	r.unionBounds(path.Bounds().Transform(r.curMat))
}

// Stroke 录制一条矢量路径描边指令
// 入参: path 路径, style 描边样式, paint 着色器
func (r *Recorder) Stroke(path Path, style StrokeStyle, paint Paint) {
	if path.Empty() {
		return
	}
	mi := r.addMatrix(r.curMat)
	pi := r.addPath(path)
	si := len(r.strokes)
	r.strokes = append(r.strokes, style)
	pni := r.addPaint(paint)
	idx := len(r.strokeOps)
	r.strokeOps = append(r.strokeOps, strokeCmd{pathIdx: pi, strokeIdx: si, paintIdx: pni, matIdx: mi})
	r.ops = append(r.ops, opStroke)
	r.opIndex = append(r.opIndex, idx)
	pad := max(style.Width, 1) * max(style.effectiveMiterLimit(), 1)
	r.unionBounds(path.Bounds().Expand(pad, pad).Transform(r.curMat))
}

// DrawImage 录制一条像素表面绘制指令
// 入参: surface 源像素表面, dst 局部目标矩形, filter 重采样模式, opacity 附加透明度
func (r *Recorder) DrawImage(surface *Surface, dst Rect, filter FilterMode, opacity float32) {
	if surface == nil || dst.Empty() || opacity <= 0 {
		return
	}
	mi := r.addMatrix(r.curMat)
	si := len(r.surfaces)
	r.surfaces = append(r.surfaces, surface)
	idx := len(r.images)
	r.images = append(r.images, imageCmd{surfIdx: si, paintIdx: -1, matIdx: mi, dst: dst, filter: filter, opacity: clampUnit32(opacity)})
	r.ops = append(r.ops, opDrawImage)
	r.opIndex = append(r.opIndex, idx)
	r.unionBounds(dst.Transform(r.curMat))
}

// DrawMask 录制一条Alpha掩码染色绘制指令
// 入参: mask 掩码表面, dst 局部目标矩形, paint 填充着色器
func (r *Recorder) DrawMask(mask *Surface, dst Rect, paint Paint) {
	if mask == nil || dst.Empty() {
		return
	}
	mi := r.addMatrix(r.curMat)
	si := len(r.surfaces)
	r.surfaces = append(r.surfaces, mask)
	pni := r.addPaint(paint)
	idx := len(r.images)
	r.images = append(r.images, imageCmd{surfIdx: si, paintIdx: pni, matIdx: mi, dst: dst, filter: FilterBilinear, opacity: 1})
	r.ops = append(r.ops, opDrawMask)
	r.opIndex = append(r.opIndex, idx)
	r.unionBounds(dst.Transform(r.curMat))
}

// DrawScene 录制一条嵌套子Scene复用指令
// 入参: sub 不可变子场景, transform 局部变换矩阵, opacity 附加透明度
func (r *Recorder) DrawScene(sub *Scene, transform Matrix, opacity float32) {
	if sub == nil || sub.Empty() || opacity <= 0 {
		return
	}
	m := r.curMat.Mul(normalizeMatrix(transform))
	mi := r.addMatrix(m)
	si := len(r.subScenes)
	r.subScenes = append(r.subScenes, sub)
	idx := len(r.subCmds)
	r.subCmds = append(r.subCmds, subSceneCmd{sceneIdx: si, matIdx: mi, opacity: clampUnit32(opacity)})
	r.ops = append(r.ops, opDrawScene)
	r.opIndex = append(r.opIndex, idx)
	if !sub.bounds.Empty() {
		r.unionBounds(sub.bounds.Transform(m))
	}
}

// PushLayer 开启新的合成图层（裁剪、透明组、混合模式、软蒙版与滤镜）
// 入参: spec 图层配置
func (r *Recorder) PushLayer(spec LayerSpec) {
	mi := r.addMatrix(r.curMat)
	li := len(r.layers)
	r.layers = append(r.layers, spec)
	idx := len(r.layerCmds)
	r.layerCmds = append(r.layerCmds, layerCmd{layerIdx: li, matIdx: mi})
	r.ops = append(r.ops, opPushLayer)
	r.opIndex = append(r.opIndex, idx)
}

// PushClip 便捷开启仅包含矢量路径裁剪的轻量图层
// 入参: path 裁剪路径, rule 填充规则
func (r *Recorder) PushClip(path Path, rule FillRule) {
	r.PushLayer(LayerSpec{Clip: path, ClipRule: rule, Opacity: 1, HasOpacity: true})
}

// PopLayer 关闭当前合成图层并合入父层
func (r *Recorder) PopLayer() {
	r.ops = append(r.ops, opPopLayer)
	r.opIndex = append(r.opIndex, 0)
}

// PopClip 便捷关闭最近开启的矢量裁剪图层
func (r *Recorder) PopClip() {
	r.PopLayer()
}

// PushTag 推入语义标签节点（供SVG导出分组或元数据标记）
// 入参: tag 标签信息
func (r *Recorder) PushTag(tag Tag) {
	idx := len(r.tags)
	r.tags = append(r.tags, tag)
	r.ops = append(r.ops, opPushTag)
	r.opIndex = append(r.opIndex, idx)
}

// PopTag 弹出最近推入的语义标签节点
func (r *Recorder) PopTag() {
	r.ops = append(r.ops, opPopTag)
	r.opIndex = append(r.opIndex, 0)
}

// Finish 冻结当前录制内容为不可变并发只读Scene
// 返回: *Scene 不可变场景
func (r *Recorder) Finish() *Scene {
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
		fills:     r.fills,
		strokeOps: r.strokeOps,
		images:    r.images,
		subCmds:   r.subCmds,
		layerCmds: r.layerCmds,
	}
	*r = Recorder{curMat: Identity()}
	return s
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

// addPaint 追加着色器并返回索引
// 入参: p 着色器
// 返回: int 着色器索引
func (r *Recorder) addPaint(p Paint) int {
	r.paints = append(r.paints, p)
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
			err = target.DrawMask(s.surfaces[c.surfIdx], c.dst, s.matrices[c.matIdx], s.paints[c.paintIdx])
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
		}
		if err != nil {
			return err
		}
	}
	return nil
}
