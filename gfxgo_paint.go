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
	"cmp"
	"math"
	"slices"
)

// 着色器类型枚举
const (
	PaintSolid PaintKind = iota
	PaintLinear
	PaintRadial
	PaintSweep
	PaintMesh
	PaintPattern
	PaintImage
	PaintShader
)

// 延展模式枚举
const (
	SpreadPad SpreadMode = iota
	SpreadReflect
	SpreadRepeat
	SpreadNone
)

// 渐变插值空间枚举
const (
	GradientInterpSRGB GradientInterpolation = iota
	GradientInterpPremul
	GradientInterpLinear
	GradientInterpOklab
)

// PaintKind 定义统一着色器类型
type PaintKind uint8

// SpreadMode 定义渐变与平铺超出[0,1]区间的延展策略
type SpreadMode uint8

// GradientInterpolation 定义渐变色标插值所采用的色彩空间
type GradientInterpolation uint8

// ColorStop 表示渐变在归一化位置处的色标
type ColorStop struct {
	Offset float64
	Color  Color
}

// MeshVertex 表示三角高洛德网格渐变的顶点与颜色
type MeshVertex struct {
	Pos   Point
	Color Color
}

// MeshTriangle 表示单个高洛德（Gouraud）着色三角形
type MeshTriangle struct {
	A, B, C MeshVertex
}

// MeshPatch 表示双三次张量积曲面片，Points[u][v]为4x4控制点网格，Colors[u][v]为四角颜色
type MeshPatch struct {
	Points [4][4]Point
	Colors [2][2]Color
}

// GradientSpec 描述线性、双圆径向、扫描角（Sweep）或函数采样渐变参数
type GradientSpec struct {
	Start, End  Point
	R0, R1      float64
	StartAngle  float64
	EndAngle    float64
	Stops       []ColorStop
	Spread      SpreadMode
	Period      float64
	ExtendStart bool
	ExtendEnd   bool
	Background  *Color
	Interp      GradientInterpolation
	Matrix      Matrix
	Sample      func(t float64) Color
	ExactSample bool
}

// MeshSpec 描述三角高洛德与双三次曲面片网格渐变参数，支持可选参数化颜色采样回调
type MeshSpec struct {
	Triangles      []MeshTriangle
	Patches        []MeshPatch
	Background     *Color
	Matrix         Matrix
	Tolerance      float64
	SampleTriangle func(triIdx int, u, v float64) Color
	SamplePatch    func(patchIdx int, u, v float64) Color
}

// PatternSpec 描述平铺矢量或位图底纹着色器
type PatternSpec struct {
	Scene   *Scene
	Surface *Surface
	Bounds  Rect
	XStep   float64
	YStep   float64
	Matrix  Matrix
	Filter  FilterMode
}

// ImagePaintSpec 描述带任意变换与重采样模式的图像或Alpha掩码着色器
type ImagePaintSpec struct {
	Surface   *Surface
	Matrix    Matrix
	Filter    FilterMode
	Spread    SpreadMode
	Opacity   float32
	AlphaMask bool
	MaskColor Color
}

// ShaderSpec 描述可编程二维局部坐标着色器，支持网格、程序纹理与自定义渐变采样
type ShaderSpec struct {
	Sample func(pt Point) Color
	Matrix Matrix
}

// Paint 表示统一着色器，支持纯色、渐变、网格、底纹、图像与可编程着色器
type Paint struct {
	Kind     PaintKind
	Color    Color
	Gradient *GradientSpec
	Mesh     *MeshSpec
	Pattern  *PatternSpec
	Image    *ImagePaintSpec
	Shader   *ShaderSpec
}

// meshTriAccel 保存预计算重心系数倒数、差分颜色与外扩包围盒的三角形加速结构，消除每像素除法与重复颜色乘法
type meshTriAccel struct {
	ax, ay     float64
	bx, by     float64
	cx, cy     float64
	uX, uY     float64
	vX, vY     float64
	minX, minY float64
	maxX, maxY float64
	padMinX    float64
	padMinY    float64
	padMaxX    float64
	padMaxY    float64
	ca, cb, cc Color
	dCa, dCb   Color
	unoccluded bool
	opaque     bool
}

// meshSpanCursor 保存水平扫描线沿X方向线性增量步进的当前命中三角形与重心坐标状态
type meshSpanCursor struct {
	bvh    *meshBVH
	dx, dy float64
	tri    *meshTriAccel
	triIdx int
	u, v   float64
	du, dv float64
	active bool
}

// meshBVHNode 保存保序包围盒层级节点及右子树偏移，不重排原始三角形顺序
type meshBVHNode struct {
	minX, minY, maxX, maxY float64
	right                  int
}

// meshBVH 保存只读网格加速结构，支持多瓦片并发无锁查询且严格保序覆盖
type meshBVH struct {
	tris     []meshTriAccel
	nodes    []meshBVHNode
	bg       *Color
	budget   *budget
	memBytes int64
}

// meshBuildState 跟踪网格细分与BVH构建期间的预算记账与取消错误
type meshBuildState struct {
	b            *budget
	reportedTris int64
	err          error
}

// Solid 构造纯色着色器
// 入参: c 非预乘颜色
// 返回: Paint 纯色着色器
func Solid(c Color) Paint {
	return Paint{Kind: PaintSolid, Color: c}
}

// LinearGradient 构造线性渐变着色器
// 入参: start 起点, end 终点, stops 色标序列, spread 延展模式
// 返回: Paint 线性渐变着色器
func LinearGradient(start, end Point, stops []ColorStop, spread SpreadMode) Paint {
	return Paint{
		Kind: PaintLinear,
		Gradient: &GradientSpec{
			Start:       start,
			End:         end,
			Stops:       cloneSortedStops(stops),
			Spread:      spread,
			ExtendStart: spread != SpreadNone,
			ExtendEnd:   spread != SpreadNone,
			Matrix:      Identity(),
		},
	}
}

// RadialGradient 构造双圆锥径向渐变着色器
// 入参: start 起始圆心, r0 起始半径, end 终止圆心, r1 终止半径, stops 色标序列, spread 延展模式
// 返回: Paint 径向渐变着色器
func RadialGradient(start Point, r0 float64, end Point, r1 float64, stops []ColorStop, spread SpreadMode) Paint {
	return Paint{
		Kind: PaintRadial,
		Gradient: &GradientSpec{
			Start:       start,
			End:         end,
			R0:          r0,
			R1:          r1,
			Stops:       cloneSortedStops(stops),
			Spread:      spread,
			ExtendStart: spread != SpreadNone,
			ExtendEnd:   spread != SpreadNone,
			Matrix:      Identity(),
		},
	}
}

// SweepGradient 构造扫描角（Conic）渐变着色器
// 入参: center 中心点, startAngle 起始弧度, endAngle 终止弧度, stops 色标序列, spread 延展模式
// 返回: Paint 扫描角渐变着色器
func SweepGradient(center Point, startAngle, endAngle float64, stops []ColorStop, spread SpreadMode) Paint {
	return Paint{
		Kind: PaintSweep,
		Gradient: &GradientSpec{
			Start:       center,
			StartAngle:  startAngle,
			EndAngle:    endAngle,
			Stops:       cloneSortedStops(stops),
			Spread:      spread,
			ExtendStart: spread != SpreadNone,
			ExtendEnd:   spread != SpreadNone,
			Matrix:      Identity(),
		},
	}
}

// MeshGradient 构造三角高洛德网格渐变着色器
// 入参: triangles 三角面列表, bg 可选背景色
// 返回: Paint 网格渐变着色器
func MeshGradient(triangles []MeshTriangle, bg *Color) Paint {
	return Paint{Kind: PaintMesh, Mesh: &MeshSpec{Triangles: slices.Clone(triangles), Background: cloneColorPtr(bg), Matrix: Identity()}}
}

// CoonsPatch 由12个边界三次贝塞尔控制点与四角颜色构造双三次Coons曲面片
// 入参: p00..p01 按下、右、上、左逆序环绕的12个边界控制点, c00..c01 对应(0,0)/(1,0)/(1,1)/(0,1)四角颜色
// 返回: MeshPatch 等价的4x4双三次张量积曲面片
func CoonsPatch(p00, p10, p20, p30, p31, p32, p33, p23, p13, p03, p02, p01 Point, c00, c10, c11, c01 Color) MeshPatch {
	var pts [4][4]Point
	pts[0][0], pts[1][0], pts[2][0], pts[3][0] = p00, p10, p20, p30
	pts[3][1], pts[3][2], pts[3][3] = p31, p32, p33
	pts[2][3], pts[1][3], pts[0][3] = p23, p13, p03
	pts[0][2], pts[0][1] = p02, p01
	coonsInner := func(corner, adjA, adjB, oppA, oppB, farA, farB, diag Point) Point {
		return Point{
			X: (-4*corner.X + 6*(adjA.X+adjB.X) - 2*(oppA.X+oppB.X) + 3*(farA.X+farB.X) - diag.X) / 9,
			Y: (-4*corner.Y + 6*(adjA.Y+adjB.Y) - 2*(oppA.Y+oppB.Y) + 3*(farA.Y+farB.Y) - diag.Y) / 9,
		}
	}
	pts[1][1] = coonsInner(p00, p01, p10, p03, p30, p31, p13, p33)
	pts[2][1] = coonsInner(p30, p31, p20, p33, p00, p01, p23, p03)
	pts[1][2] = coonsInner(p03, p02, p13, p00, p33, p32, p10, p30)
	pts[2][2] = coonsInner(p33, p32, p23, p30, p03, p02, p20, p00)
	return MeshPatch{
		Points: pts,
		Colors: [2][2]Color{{c00, c01}, {c10, c11}},
	}
}

// MeshPatchGradient 构造双三次曲面片网格渐变着色器
// 入参: patches 双三次曲面片列表, bg 可选背景色
// 返回: Paint 网格渐变着色器
func MeshPatchGradient(patches []MeshPatch, bg *Color) Paint {
	return Paint{Kind: PaintMesh, Mesh: &MeshSpec{Patches: slices.Clone(patches), Background: cloneColorPtr(bg), Matrix: Identity()}}
}

// PatternPaint 构造平铺矢量或位图底纹着色器
// 入参: spec 底纹参数配置
// 返回: Paint 底纹着色器
func PatternPaint(spec PatternSpec) Paint {
	cp := spec
	cp.Matrix = normalizeMatrix(cp.Matrix)
	return Paint{Kind: PaintPattern, Pattern: &cp}
}

// ImagePaint 构造图像着色器
// 入参: s 图像表面, m 局部到设备/画布变换矩阵, filter 重采样模式
// 返回: Paint 图像着色器
func ImagePaint(s *Surface, m Matrix, filter FilterMode) Paint {
	return Paint{
		Kind: PaintImage,
		Image: &ImagePaintSpec{
			Surface: s,
			Matrix:  normalizeMatrix(m),
			Filter:  filter,
			Spread:  SpreadNone,
			Opacity: 1,
		},
	}
}

// ShaderPaint 构造自定义局部坐标二维着色器
// 入参: sample 局部坐标非预乘颜色采样函数, m 着色器局部变换矩阵
// 返回: Paint 可编程着色器
func ShaderPaint(sample func(pt Point) Color, m Matrix) Paint {
	return Paint{
		Kind: PaintShader,
		Shader: &ShaderSpec{
			Sample: sample,
			Matrix: normalizeMatrix(m),
		},
	}
}

// cloneColorPtr 复制可选颜色指针防止外部修改影响不可变着色器
// 入参: c 可选颜色指针
// 返回: *Color 独立颜色副本
func cloneColorPtr(c *Color) *Color {
	if c == nil {
		return nil
	}
	return new(*c)
}

// cloneSortedStops 复制并按Offset升序排列色标切片
// 入参: stops 原始色标
// 返回: []ColorStop 排序副本
func cloneSortedStops(stops []ColorStop) []ColorStop {
	if len(stops) == 0 {
		return nil
	}
	out := make([]ColorStop, len(stops))
	copy(out, stops)
	slices.SortStableFunc(out, func(a, b ColorStop) int {
		return cmp.Compare(a.Offset, b.Offset)
	})
	return out
}

// sampleGradientAt 在渐变局部坐标处采样非预乘颜色
// 入参: kind 渐变类型, g 渐变参数, pt 局部坐标
// 返回: Color 采样颜色, bool 是否命中有效区域
func sampleGradientAt(kind PaintKind, g *GradientSpec, pt Point) (Color, bool) {
	if g == nil {
		return Transparent, false
	}
	var t float64
	switch kind {
	case PaintLinear:
		d := g.End.Sub(g.Start)
		lenSq := d.LenSq()
		if lenSq <= 1e-18 {
			t = 0
		} else {
			t = pt.Sub(g.Start).Dot(d) / lenSq
		}
	case PaintRadial:
		val, ok := solveTwoCircleRadial(g.Start, g.R0, g.End, g.R1, pt, g.ExtendStart, g.ExtendEnd)
		if !ok {
			if g.Background != nil {
				return *g.Background, true
			}
			return Transparent, false
		}
		t = val
	case PaintSweep:
		span := g.EndAngle - g.StartAngle
		if math.Abs(span) <= 1e-12 {
			if g.Background != nil {
				return *g.Background, true
			}
			return Transparent, false
		}
		ang := math.Atan2(pt.Y-g.Start.Y, pt.X-g.Start.X) - g.StartAngle
		if span < 0 {
			ang = -ang
			span = -span
		}
		ang = math.Mod(ang, 2*math.Pi)
		if ang < 0 {
			ang += 2 * math.Pi
			if ang >= 2*math.Pi {
				ang = 0
			}
		}
		t = ang / span
	default:
		return Transparent, false
	}
	t, ok := applySpread(t, g.Spread, g.Period, g.ExtendStart, g.ExtendEnd)
	if !ok {
		if g.Background != nil {
			return *g.Background, true
		}
		return Transparent, false
	}
	return evalGradientColor(g, t), true
}

// solveTwoCircleRadial 在允许的延展域内求解双圆径向渐变最大合法非负半径参数t
// 入参: c0 起始圆心, r0 起始半径, c1 终止圆心, r1 终止半径, p 查询点, extStart 起点延展, extEnd 终点延展
// 返回: float64 渐变参数t, bool 是否有解
func solveTwoCircleRadial(c0 Point, r0 float64, c1 Point, r1 float64, p Point, extStart, extEnd bool) (float64, bool) {
	dx, dy, dr := c1.X-c0.X, c1.Y-c0.Y, r1-r0
	px, py := p.X-c0.X, p.Y-c0.Y
	a := dx*dx + dy*dy - dr*dr
	b := -2 * (px*dx + py*dy + r0*dr)
	c := px*px + py*py - r0*r0
	t0, t1 := math.NaN(), math.NaN()
	if math.Abs(a) <= 1e-12 {
		if math.Abs(b) <= 1e-12 {
			return 0, false
		}
		t0 = -c / b
	} else {
		disc := b*b - 4*a*c
		if disc < 0 {
			return 0, false
		}
		q := -0.5 * (b + math.Copysign(math.Sqrt(disc), b))
		if q == 0 {
			t0 = -b / (2 * a)
		} else {
			t0, t1 = q/a, c/q
		}
	}
	best := math.Inf(-1)
	if t0-t0 == 0 && r0+t0*dr >= -1e-9 && (t0 >= 0 || extStart) && (t0 <= 1 || extEnd) {
		best = t0
	}
	if t1-t1 == 0 && r0+t1*dr >= -1e-9 && (t1 >= 0 || extStart) && (t1 <= 1 || extEnd) && t1 > best {
		best = t1
	}
	return best, best > math.Inf(-1)
}

// applySpread 按延展策略与周期将参数t映射回[0,1]，超界且不延展时返回false
// 入参: t 原始参数, mode 延展模式, period 重复或反射周期（<=0按1处理）, extStart 起点延展, extEnd 终点延展
// 返回: float64 映射参数, bool 是否有效
func applySpread(t float64, mode SpreadMode, period float64, extStart, extEnd bool) (float64, bool) {
	if t-t != 0 {
		return 0, false
	}
	if (t < 0 && !extStart) || (t > 1 && !extEnd) {
		return 0, false
	}
	if period <= 0 {
		period = 1
	}
	switch mode {
	case SpreadRepeat:
		t = math.Mod(t, period)
		if t < 0 {
			t += period
		}
		return t / period, true
	case SpreadReflect:
		v := math.Mod(t, 2*period) / period
		if v < 0 {
			v += 2
		}
		if v > 1 {
			v = 2 - v
		}
		return v, true
	default:
		if t < 0 {
			return 0, true
		}
		if t > 1 {
			return 1, true
		}
		return t, true
	}
}

// evalGradientColor 根据自定义采样函数或有序色标计算归一化位置t的颜色
// 入参: g 渐变参数, t 归一化位置[0,1]
// 返回: Color 采样颜色
func evalGradientColor(g *GradientSpec, t float64) Color {
	if g.Sample != nil {
		return g.Sample(t)
	}
	stops := g.Stops
	if len(stops) == 0 {
		return Transparent
	}
	if len(stops) == 1 || t <= stops[0].Offset {
		return stops[0].Color
	}
	last := stops[len(stops)-1]
	if t >= last.Offset {
		return last.Color
	}
	lo, hi := 0, len(stops)-1
	for lo+1 < hi {
		mid := (lo + hi) >> 1
		if stops[mid].Offset <= t {
			lo = mid
		} else {
			hi = mid
		}
	}
	s0, s1 := stops[lo], stops[hi]
	span := s1.Offset - s0.Offset
	if span <= 1e-12 {
		return s1.Color
	}
	f := float32((t - s0.Offset) / span)
	switch g.Interp {
	case GradientInterpPremul:
		return s0.Color.Lerp(s1.Color, f)
	case GradientInterpOklab:
		return s0.Color.LerpOklab(s1.Color, f)
	case GradientInterpLinear:
		l0 := SRGB().ToLinear(s0.Color)
		l1 := SRGB().ToLinear(s1.Color)
		return SRGB().FromLinear(l0.Lerp(l1, f))
	default:
		u := 1 - f
		return Color{
			R: s0.Color.R*u + s1.Color.R*f,
			G: s0.Color.G*u + s1.Color.G*f,
			B: s0.Color.B*u + s1.Color.B*f,
			A: s0.Color.A*u + s1.Color.A*f,
		}
	}
}

// buildMeshBVH 将网格三角形与双三次曲面片自适应展开并构建保序BVH加速结构
// 入参: m 网格渐变参数, tol 曲面细分几何平直度容差
// 返回: *meshBVH 只读网格加速结构
func buildMeshBVH(m *MeshSpec, tol float64) *meshBVH {
	bvh, _ := buildMeshBVHBudget(nil, m, tol)
	return bvh
}

// buildMeshBVHBudget 在可选预算与取消上下文约束下将网格展开并构建保序BVH加速结构
// 入参: b 可选预算跟踪器, m 网格渐变参数, tol 曲面细分几何平直度容差
// 返回: *meshBVH 只读网格加速结构, error 取消或预算错误
func buildMeshBVHBudget(b *budget, m *MeshSpec, tol float64) (*meshBVH, error) {
	if m == nil {
		return nil, nil
	}
	if b != nil {
		if err := b.checkContext(); err != nil {
			return nil, err
		}
	}
	if m.Tolerance > 0 {
		tol = m.Tolerance
	}
	if tol <= 0 {
		tol = 0.25
	}
	const meshTriAccelBytes = 216
	const meshBVHNodeBytes = 40
	initCap := min(len(m.Triangles)+min(len(m.Patches), 4096)*16, 65536)
	bvh := &meshBVH{
		tris:   make([]meshTriAccel, 0, initCap),
		bg:     m.Background,
		budget: b,
	}
	st := &meshBuildState{b: b}
	flushBudget := func(force bool) bool {
		if st.err != nil {
			return false
		}
		if st.b == nil {
			return true
		}
		cur := int64(len(bvh.tris))
		delta := cur - st.reportedTris
		if !force && delta < 64 {
			return true
		}
		if err := st.b.checkContext(); err != nil {
			st.err = err
			return false
		}
		if delta > 0 {
			if err := st.b.addEdges(delta * 3); err != nil {
				st.err = err
				return false
			}
			mem := delta * meshTriAccelBytes
			if err := st.b.addMemory(mem); err != nil {
				st.err = err
				return false
			}
			bvh.memBytes += mem
			st.reportedTris = cur
		}
		return true
	}
	for i, tri := range m.Triangles {
		if b != nil && i&63 == 0 {
			if err := b.checkContext(); err != nil {
				bvh.release()
				return nil, err
			}
		}
		if m.SampleTriangle != nil {
			emitted := 0
			ca := m.SampleTriangle(i, 0, 0)
			cb := m.SampleTriangle(i, 1, 0)
			cc := m.SampleTriangle(i, 0, 1)
			triangulateSampledTriangle(bvh, st, i, tri.A.Pos, tri.B.Pos, tri.C.Pos, ca, cb, cc, m.SampleTriangle, 0, 0, 1, 0, 0, 1, 0, &emitted)
			if !flushBudget(false) {
				bvh.release()
				return nil, st.err
			}
			continue
		}
		bvh.appendTriangle(tri.A, tri.B, tri.C)
		if !flushBudget(false) {
			bvh.release()
			return nil, st.err
		}
	}
	flatLimit := tol * 8
	for i, patch := range m.Patches {
		if b != nil && i&15 == 0 {
			if err := b.checkContext(); err != nil {
				bvh.release()
				return nil, err
			}
		}
		emitted := 0
		cols := patch.Colors
		if m.SamplePatch != nil {
			cols = [2][2]Color{
				{m.SamplePatch(i, 0, 0), m.SamplePatch(i, 0, 1)},
				{m.SamplePatch(i, 1, 0), m.SamplePatch(i, 1, 1)},
			}
		}
		triangulateMeshPatch(bvh, st, i, patch.Points, cols, m.SamplePatch, 0, 1, 0, 1, flatLimit, 0, &emitted)
		if !flushBudget(false) {
			bvh.release()
			return nil, st.err
		}
	}
	if !flushBudget(true) {
		bvh.release()
		return nil, st.err
	}
	if len(bvh.tris) > 8 {
		nodeCap := len(bvh.tris)/4 + 2
		if b != nil {
			nodeMem := int64(nodeCap) * meshBVHNodeBytes
			if err := b.addMemory(nodeMem); err != nil {
				bvh.release()
				return nil, err
			}
			bvh.memBytes += nodeMem
		}
		bvh.nodes = make([]meshBVHNode, 0, nodeCap)
		bvh.buildNode(0, len(bvh.tris))
	}
	if err := bvh.markUnoccluded(b); err != nil {
		bvh.release()
		return nil, err
	}
	return bvh, nil
}

// unpremulColor 将预乘浮点颜色还原为非预乘Color
// 入参: pm 预乘浮点颜色
// 返回: Color 非预乘浮点颜色
func unpremulColor(pm Color) Color {
	if pm.A <= 1e-7 {
		return Transparent
	}
	if pm.A >= 1-1e-6 {
		return Color{R: pm.R, G: pm.G, B: pm.B, A: clampUnit32(pm.A)}
	}
	inv := 1 / pm.A
	return Color{R: pm.R * inv, G: pm.G * inv, B: pm.B * inv, A: pm.A}
}

// meshTriStrictOverlap 用2D分离轴定理精确判断两个三角形是否存在严格非零面积内部重叠
// 入参: a 三角形A, b 三角形B
// 返回: bool 是否存在内部重叠
func meshTriStrictOverlap(a, b *meshTriAccel) bool {
	if a.maxX <= b.minX || b.maxX <= a.minX || a.maxY <= b.minY || b.maxY <= a.minY {
		return false
	}
	pa := [3][2]float64{{a.ax, a.ay}, {a.bx, a.by}, {a.cx, a.cy}}
	pb := [3][2]float64{{b.ax, b.ay}, {b.bx, b.by}, {b.cx, b.cy}}
	for _, tri := range [2][3][2]float64{pa, pb} {
		for k := range 3 {
			p0 := tri[k]
			p1 := tri[(k+1)%3]
			nx := p0[1] - p1[1]
			ny := p1[0] - p0[0]
			if nx == 0 && ny == 0 {
				continue
			}
			minA := nx*pa[0][0] + ny*pa[0][1]
			maxA := minA
			for i := 1; i < 3; i++ {
				v := nx*pa[i][0] + ny*pa[i][1]
				if v < minA {
					minA = v
				}
				if v > maxA {
					maxA = v
				}
			}
			minB := nx*pb[0][0] + ny*pb[0][1]
			maxB := minB
			for i := 1; i < 3; i++ {
				v := nx*pb[i][0] + ny*pb[i][1]
				if v < minB {
					minB = v
				}
				if v > maxB {
					maxB = v
				}
			}
			if maxA <= minB || maxB <= minA {
				return false
			}
		}
	}
	return true
}

// newMeshSpanCursor 创建绑定单行步进向量(dx,dy)的网格扫描线游标
// 入参: bvh 网格加速结构, dx 单像素局部X步进, dy 单像素局部Y步进
// 返回: meshSpanCursor 扫描线游标
func newMeshSpanCursor(bvh *meshBVH, dx, dy float64) meshSpanCursor {
	return meshSpanCursor{bvh: bvh, dx: dx, dy: dy}
}

// triangulateSampledTriangle 对带参数采样回调的三角形递归透传已求值顶点与中点颜色并按预乘颜色误差自适应细分
// 入参: dst 网格加速构造器, st 预算状态, triIdx 源三角形索引, pa/pb/pc 三顶点位置, ca/cb/cc 已求值顶点颜色, sampleFn 参数采样回调, ua/va/ub/vb/uc/vc 三顶点参数坐标, depth 递归深度, emitted 已输出计数
func triangulateSampledTriangle(dst *meshBVH, st *meshBuildState, triIdx int, pa, pb, pc Point, ca, cb, cc Color, sampleFn func(int, float64, float64) Color, ua, va, ub, vb, uc, vc float64, depth int, emitted *int) {
	if st != nil && st.err != nil {
		return
	}
	if depth < 4 && *emitted < 16384 {
		if st != nil && st.b != nil && (*emitted)&63 == 0 {
			if err := st.b.checkContext(); err != nil {
				st.err = err
				return
			}
		}
		uab, vab := (ua+ub)*0.5, (va+vb)*0.5
		ubc, vbc := (ub+uc)*0.5, (vb+vc)*0.5
		uca, vca := (uc+ua)*0.5, (vc+va)*0.5
		ucen, vcen := (ua+ub+uc)/3.0, (va+vb+vc)/3.0
		cab := sampleFn(triIdx, uab, vab)
		cbc := sampleFn(triIdx, ubc, vbc)
		cca := sampleFn(triIdx, uca, vca)
		ccen := sampleFn(triIdx, ucen, vcen)
		const colorTol = float32(0.015)
		pma, pmb, pmc := ca.Premul(), cb.Premul(), cc.Premul()
		pmAB := Color{R: (pma.R + pmb.R) * 0.5, G: (pma.G + pmb.G) * 0.5, B: (pma.B + pmb.B) * 0.5, A: (pma.A + pmb.A) * 0.5}
		pmBC := Color{R: (pmb.R + pmc.R) * 0.5, G: (pmb.G + pmc.G) * 0.5, B: (pmb.B + pmc.B) * 0.5, A: (pmb.A + pmc.A) * 0.5}
		pmCA := Color{R: (pmc.R + pma.R) * 0.5, G: (pmc.G + pma.G) * 0.5, B: (pmc.B + pma.B) * 0.5, A: (pmc.A + pma.A) * 0.5}
		pmCen := Color{R: (pma.R + pmb.R + pmc.R) / 3, G: (pma.G + pmb.G + pmc.G) / 3, B: (pma.B + pmb.B + pmc.B) / 3, A: (pma.A + pmb.A + pmc.A) / 3}
		if colorMaxDiff(cab.Premul(), pmAB) > colorTol ||
			colorMaxDiff(cbc.Premul(), pmBC) > colorTol ||
			colorMaxDiff(cca.Premul(), pmCA) > colorTol ||
			colorMaxDiff(ccen.Premul(), pmCen) > colorTol {
			pab := Point{X: (pa.X + pb.X) * 0.5, Y: (pa.Y + pb.Y) * 0.5}
			pbc := Point{X: (pb.X + pc.X) * 0.5, Y: (pb.Y + pc.Y) * 0.5}
			pca := Point{X: (pc.X + pa.X) * 0.5, Y: (pc.Y + pa.Y) * 0.5}
			triangulateSampledTriangle(dst, st, triIdx, pa, pab, pca, ca, cab, cca, sampleFn, ua, va, uab, vab, uca, vca, depth+1, emitted)
			triangulateSampledTriangle(dst, st, triIdx, pab, pb, pbc, cab, cb, cbc, sampleFn, uab, vab, ub, vb, ubc, vbc, depth+1, emitted)
			triangulateSampledTriangle(dst, st, triIdx, pca, pbc, pc, cca, cbc, cc, sampleFn, uca, vca, ubc, vbc, uc, vc, depth+1, emitted)
			triangulateSampledTriangle(dst, st, triIdx, pab, pbc, pca, cab, cbc, cca, sampleFn, uab, vab, ubc, vbc, uca, vca, depth+1, emitted)
			return
		}
	}
	dst.appendTriangleChecked(st,
		MeshVertex{Pos: pa, Color: ca},
		MeshVertex{Pos: pb, Color: cb},
		MeshVertex{Pos: pc, Color: cc},
	)
	*emitted++
}

// triangulateMeshPatch 按二阶导数平直度与可选函数预乘颜色误差自适应细分双三次曲面片并递归透传已求值角点与中点颜色
// 入参: dst 网格加速构造器, st 预算状态, patchIdx 曲面片索引, pts 4x4控制点网格, cols 四角颜色（sampleFn非nil时为当前子片已求值四角颜色）, sampleFn 可选参数颜色回调, u0 起始u, u1 结束u, v0 起始v, v1 结束v, flatLimit 平直度阈值, depth 递归深度, emitted 已输出计数
func triangulateMeshPatch(dst *meshBVH, st *meshBuildState, patchIdx int, pts [4][4]Point, cols [2][2]Color, sampleFn func(int, float64, float64) Color, u0, u1, v0, v1, flatLimit float64, depth int, emitted *int) {
	if st != nil && st.err != nil {
		return
	}
	if st != nil && st.b != nil && (*emitted)&63 == 0 {
		if err := st.b.checkContext(); err != nil {
			st.err = err
			return
		}
	}
	needU, needV := false, false
	if depth < 10 && *emitted < 65536 {
		var duu2, dvv2, duv2 float64
		for i := range 4 {
			for j := range 4 {
				a := pts[i][j]
				if i < 2 {
					b, c := pts[i+1][j], pts[i+2][j]
					dx, dy := c.X-2*b.X+a.X, c.Y-2*b.Y+a.Y
					if d := dx*dx + dy*dy; d > duu2 {
						duu2 = d
					}
				}
				if j < 2 {
					b, c := pts[i][j+1], pts[i][j+2]
					dx, dy := c.X-2*b.X+a.X, c.Y-2*b.Y+a.Y
					if d := dx*dx + dy*dy; d > dvv2 {
						dvv2 = d
					}
				}
				if i < 3 && j < 3 {
					b, c, d := pts[i+1][j], pts[i][j+1], pts[i+1][j+1]
					dx, dy := d.X-b.X-c.X+a.X, d.Y-b.Y-c.Y+a.Y
					if v := dx*dx + dy*dy; v > duv2 {
						duv2 = v
					}
				}
			}
		}
		duu := 6 * math.Sqrt(duu2)
		dvv := 6 * math.Sqrt(dvv2)
		duv := 9 * math.Sqrt(duv2)
		needU = duu+duv > flatLimit
		needV = dvv+duv > flatLimit
	}
	um, vm := (u0+u1)*0.5, (v0+v1)*0.5
	var cm0, cm1, c0m, c1m, cmm Color
	hasU, hasV, hasMid := false, false, false
	if sampleFn != nil && depth < 6 && *emitted < 65536 && (!needU || !needV) {
		p00, p01, p10, p11 := cols[0][0].Premul(), cols[0][1].Premul(), cols[1][0].Premul(), cols[1][1].Premul()
		const colorTol = float32(0.015)
		if !needU {
			cm0 = sampleFn(patchIdx, um, v0)
			cm1 = sampleFn(patchIdx, um, v1)
			hasU = true
			pm0 := Color{R: (p00.R + p10.R) * 0.5, G: (p00.G + p10.G) * 0.5, B: (p00.B + p10.B) * 0.5, A: (p00.A + p10.A) * 0.5}
			pm1 := Color{R: (p01.R + p11.R) * 0.5, G: (p01.G + p11.G) * 0.5, B: (p01.B + p11.B) * 0.5, A: (p01.A + p11.A) * 0.5}
			if colorMaxDiff(cm0.Premul(), pm0) > colorTol || colorMaxDiff(cm1.Premul(), pm1) > colorTol {
				needU = true
			}
		}
		if !needV {
			c0m = sampleFn(patchIdx, u0, vm)
			c1m = sampleFn(patchIdx, u1, vm)
			hasV = true
			p0m := Color{R: (p00.R + p01.R) * 0.5, G: (p00.G + p01.G) * 0.5, B: (p00.B + p01.B) * 0.5, A: (p00.A + p01.A) * 0.5}
			p1m := Color{R: (p10.R + p11.R) * 0.5, G: (p10.G + p11.G) * 0.5, B: (p10.B + p11.B) * 0.5, A: (p10.A + p11.A) * 0.5}
			if colorMaxDiff(c0m.Premul(), p0m) > colorTol || colorMaxDiff(c1m.Premul(), p1m) > colorTol {
				needV = true
			}
		}
		if !needU && !needV {
			cmm = sampleFn(patchIdx, um, vm)
			hasMid = true
			pmm := Color{
				R: (p00.R + p10.R + p01.R + p11.R) * 0.25,
				G: (p00.G + p10.G + p01.G + p11.G) * 0.25,
				B: (p00.B + p10.B + p01.B + p11.B) * 0.25,
				A: (p00.A + p10.A + p01.A + p11.A) * 0.25,
			}
			if colorMaxDiff(cmm.Premul(), pmm) > colorTol {
				needU, needV = true, true
			}
		}
	}
	if !needU && !needV {
		var c00, c10, c01, c11 Color
		if sampleFn != nil {
			c00, c01, c10, c11 = cols[0][0], cols[0][1], cols[1][0], cols[1][1]
		} else {
			c00 = bilerpPatchColor(cols, u0, v0)
			c10 = bilerpPatchColor(cols, u1, v0)
			c01 = bilerpPatchColor(cols, u0, v1)
			c11 = bilerpPatchColor(cols, u1, v1)
		}
		v00 := MeshVertex{Pos: pts[0][0], Color: c00}
		v10 := MeshVertex{Pos: pts[3][0], Color: c10}
		v01 := MeshVertex{Pos: pts[0][3], Color: c01}
		v11 := MeshVertex{Pos: pts[3][3], Color: c11}
		dst.appendTriangleChecked(st, v00, v10, v01)
		dst.appendTriangleChecked(st, v10, v11, v01)
		*emitted += 2
		return
	}
	if needU && needV {
		left, right := splitMeshPatchU(pts)
		lb, lt := splitMeshPatchV(left)
		rb, rt := splitMeshPatchV(right)
		if sampleFn != nil {
			if !hasU {
				cm0 = sampleFn(patchIdx, um, v0)
				cm1 = sampleFn(patchIdx, um, v1)
			}
			if !hasV {
				c0m = sampleFn(patchIdx, u0, vm)
				c1m = sampleFn(patchIdx, u1, vm)
			}
			if !hasMid {
				cmm = sampleFn(patchIdx, um, vm)
			}
			triangulateMeshPatch(dst, st, patchIdx, lb, [2][2]Color{{cols[0][0], c0m}, {cm0, cmm}}, sampleFn, u0, um, v0, vm, flatLimit, depth+1, emitted)
			triangulateMeshPatch(dst, st, patchIdx, rb, [2][2]Color{{cm0, cmm}, {cols[1][0], c1m}}, sampleFn, um, u1, v0, vm, flatLimit, depth+1, emitted)
			triangulateMeshPatch(dst, st, patchIdx, lt, [2][2]Color{{c0m, cols[0][1]}, {cmm, cm1}}, sampleFn, u0, um, vm, v1, flatLimit, depth+1, emitted)
			triangulateMeshPatch(dst, st, patchIdx, rt, [2][2]Color{{cmm, cm1}, {c1m, cols[1][1]}}, sampleFn, um, u1, vm, v1, flatLimit, depth+1, emitted)
			return
		}
		triangulateMeshPatch(dst, st, patchIdx, lb, cols, nil, u0, um, v0, vm, flatLimit, depth+1, emitted)
		triangulateMeshPatch(dst, st, patchIdx, rb, cols, nil, um, u1, v0, vm, flatLimit, depth+1, emitted)
		triangulateMeshPatch(dst, st, patchIdx, lt, cols, nil, u0, um, vm, v1, flatLimit, depth+1, emitted)
		triangulateMeshPatch(dst, st, patchIdx, rt, cols, nil, um, u1, vm, v1, flatLimit, depth+1, emitted)
		return
	}
	if needU {
		left, right := splitMeshPatchU(pts)
		if sampleFn != nil {
			if !hasU {
				cm0 = sampleFn(patchIdx, um, v0)
				cm1 = sampleFn(patchIdx, um, v1)
			}
			triangulateMeshPatch(dst, st, patchIdx, left, [2][2]Color{{cols[0][0], cols[0][1]}, {cm0, cm1}}, sampleFn, u0, um, v0, v1, flatLimit, depth+1, emitted)
			triangulateMeshPatch(dst, st, patchIdx, right, [2][2]Color{{cm0, cm1}, {cols[1][0], cols[1][1]}}, sampleFn, um, u1, v0, v1, flatLimit, depth+1, emitted)
			return
		}
		triangulateMeshPatch(dst, st, patchIdx, left, cols, nil, u0, um, v0, v1, flatLimit, depth+1, emitted)
		triangulateMeshPatch(dst, st, patchIdx, right, cols, nil, um, u1, v0, v1, flatLimit, depth+1, emitted)
		return
	}
	bottom, top := splitMeshPatchV(pts)
	if sampleFn != nil {
		if !hasV {
			c0m = sampleFn(patchIdx, u0, vm)
			c1m = sampleFn(patchIdx, u1, vm)
		}
		triangulateMeshPatch(dst, st, patchIdx, bottom, [2][2]Color{{cols[0][0], c0m}, {cols[1][0], c1m}}, sampleFn, u0, u1, v0, vm, flatLimit, depth+1, emitted)
		triangulateMeshPatch(dst, st, patchIdx, top, [2][2]Color{{c0m, cols[0][1]}, {c1m, cols[1][1]}}, sampleFn, u0, u1, vm, v1, flatLimit, depth+1, emitted)
		return
	}
	triangulateMeshPatch(dst, st, patchIdx, bottom, cols, nil, u0, u1, v0, vm, flatLimit, depth+1, emitted)
	triangulateMeshPatch(dst, st, patchIdx, top, cols, nil, u0, u1, vm, v1, flatLimit, depth+1, emitted)
}

// colorMaxDiff 返回两个颜色在四个通道上的最大绝对差值
// 入参: a 颜色A, b 颜色B
// 返回: float32 最大通道差值
func colorMaxDiff(a, b Color) float32 {
	dr := abs32(a.R - b.R)
	dg := abs32(a.G - b.G)
	db := abs32(a.B - b.B)
	da := abs32(a.A - b.A)
	return max(max(dr, dg), max(db, da))
}

// splitMeshCubic 将三次贝塞尔曲线在中点一分为二
// 入参: p0 起点, p1 第一控制点, p2 第二控制点, p3 终点
// 返回: [4]Point 左半段, [4]Point 右半段
func splitMeshCubic(p0, p1, p2, p3 Point) ([4]Point, [4]Point) {
	m01 := Point{X: (p0.X + p1.X) * 0.5, Y: (p0.Y + p1.Y) * 0.5}
	m12 := Point{X: (p1.X + p2.X) * 0.5, Y: (p1.Y + p2.Y) * 0.5}
	m23 := Point{X: (p2.X + p3.X) * 0.5, Y: (p2.Y + p3.Y) * 0.5}
	m012 := Point{X: (m01.X + m12.X) * 0.5, Y: (m01.Y + m12.Y) * 0.5}
	m123 := Point{X: (m12.X + m23.X) * 0.5, Y: (m12.Y + m23.Y) * 0.5}
	mid := Point{X: (m012.X + m123.X) * 0.5, Y: (m012.Y + m123.Y) * 0.5}
	return [4]Point{p0, m01, m012, mid}, [4]Point{mid, m123, m23, p3}
}

// splitMeshPatchU 沿u中点将4x4双三次曲面切分为左右两片
// 入参: p 曲面控制点网格
// 返回: [4][4]Point 左半片, [4][4]Point 右半片
func splitMeshPatchU(p [4][4]Point) ([4][4]Point, [4][4]Point) {
	var left, right [4][4]Point
	for j := range 4 {
		l, r := splitMeshCubic(p[0][j], p[1][j], p[2][j], p[3][j])
		for i := range 4 {
			left[i][j], right[i][j] = l[i], r[i]
		}
	}
	return left, right
}

// splitMeshPatchV 沿v中点将4x4双三次曲面切分为上下两片
// 入参: p 曲面控制点网格
// 返回: [4][4]Point 下半片, [4][4]Point 上半片
func splitMeshPatchV(p [4][4]Point) ([4][4]Point, [4][4]Point) {
	var bottom, top [4][4]Point
	for i := range 4 {
		bottom[i], top[i] = splitMeshCubic(p[i][0], p[i][1], p[i][2], p[i][3])
	}
	return bottom, top
}

// bilerpPatchColor 在预乘Alpha空间内对双三次曲面片四角颜色执行参数(u,v)双线性插值
// 入参: cols 四角颜色, u 横向参数, v 纵向参数
// 返回: Color 非预乘插值颜色
func bilerpPatchColor(cols [2][2]Color, u, v float64) Color {
	p00, p01 := cols[0][0].Premul(), cols[0][1].Premul()
	p10, p11 := cols[1][0].Premul(), cols[1][1].Premul()
	fu, fv := float32(u), float32(v)
	iu, iv := 1-fu, 1-fv
	w00, w10, w01, w11 := iu*iv, fu*iv, iu*fv, fu*fv
	return unpremulColor(Color{
		R: p00.R*w00 + p10.R*w10 + p01.R*w01 + p11.R*w11,
		G: p00.G*w00 + p10.G*w10 + p01.G*w01 + p11.G*w11,
		B: p00.B*w00 + p10.B*w10 + p01.B*w01 + p11.B*w11,
		A: p00.A*w00 + p10.A*w10 + p01.A*w01 + p11.A*w11,
	})
}

// packPremulColorRGBA8 将预乘浮点Color直接量化打包为小端RGBA8像素，免除反预乘与重预乘往返
// 入参: pm 预乘浮点颜色
// 返回: uint32 小端打包预乘RGBA8像素
func packPremulColorRGBA8(pm Color) uint32 {
	if pm.A <= 1e-7 {
		return 0
	}
	r := uint32(clampByte32(pm.R * 255))
	g := uint32(clampByte32(pm.G * 255))
	b := uint32(clampByte32(pm.B * 255))
	a := uint32(clampByte32(pm.A * 255))
	return r | g<<8 | b<<16 | a<<24
}

// release 归还网格BVH记账的临时预算内存
func (m *meshBVH) release() {
	if m == nil {
		return
	}
	if m.budget != nil && m.memBytes > 0 {
		m.budget.releaseMemory(m.memBytes)
	}
	m.budget = nil
	m.memBytes = 0
}

// appendTriangleChecked 追加三角形并按批量节奏检查预算与取消状态
// 入参: st 预算状态, a 顶点A, b 顶点B, c 顶点C
func (m *meshBVH) appendTriangleChecked(st *meshBuildState, a, b, c MeshVertex) {
	if st != nil && st.err != nil {
		return
	}
	m.appendTriangle(a, b, c)
	if st == nil || st.b == nil {
		return
	}
	cur := int64(len(m.tris))
	delta := cur - st.reportedTris
	if delta < 64 {
		return
	}
	if err := st.b.checkContext(); err != nil {
		st.err = err
		return
	}
	if err := st.b.addEdges(delta * 3); err != nil {
		st.err = err
		return
	}
	const meshTriAccelBytes = 216
	mem := delta * meshTriAccelBytes
	if err := st.b.addMemory(mem); err != nil {
		st.err = err
		return
	}
	m.memBytes += mem
	st.reportedTris = cur
}

// appendTriangle 预计算单个三角形的重心系数、预乘差分颜色与外扩包围盒并追加到加速列表
// 入参: a 顶点A, b 顶点B, c 顶点C
func (m *meshBVH) appendTriangle(a, b, c MeshVertex) {
	det := (b.Pos.Y-c.Pos.Y)*(a.Pos.X-c.Pos.X) + (c.Pos.X-b.Pos.X)*(a.Pos.Y-c.Pos.Y)
	if math.IsNaN(det) || math.IsInf(det, 0) || math.Abs(det) <= 1e-18 {
		return
	}
	inv := 1 / det
	minX := min(a.Pos.X, min(b.Pos.X, c.Pos.X))
	minY := min(a.Pos.Y, min(b.Pos.Y, c.Pos.Y))
	maxX := max(a.Pos.X, max(b.Pos.X, c.Pos.X))
	maxY := max(a.Pos.Y, max(b.Pos.Y, c.Pos.Y))
	padX := 2e-6*(maxX-minX) + 1e-12*max(math.Abs(minX), math.Abs(maxX)) + 1e-12
	padY := 2e-6*(maxY-minY) + 1e-12*max(math.Abs(minY), math.Abs(maxY)) + 1e-12
	pa, pb, pc := a.Color.Premul(), b.Color.Premul(), c.Color.Premul()
	m.tris = append(m.tris, meshTriAccel{
		ax:      a.Pos.X,
		ay:      a.Pos.Y,
		bx:      b.Pos.X,
		by:      b.Pos.Y,
		cx:      c.Pos.X,
		cy:      c.Pos.Y,
		uX:      (b.Pos.Y - c.Pos.Y) * inv,
		uY:      (c.Pos.X - b.Pos.X) * inv,
		vX:      (c.Pos.Y - a.Pos.Y) * inv,
		vY:      (a.Pos.X - c.Pos.X) * inv,
		minX:    minX,
		minY:    minY,
		maxX:    maxX,
		maxY:    maxY,
		padMinX: minX - padX,
		padMinY: minY - padY,
		padMaxX: maxX + padX,
		padMaxY: maxY + padY,
		ca:      pa,
		cb:      pb,
		cc:      pc,
		dCa:     Color{R: pa.R - pc.R, G: pa.G - pc.G, B: pa.B - pc.B, A: pa.A - pc.A},
		dCb:     Color{R: pb.R - pc.R, G: pb.G - pc.G, B: pb.B - pc.B, A: pb.A - pc.A},
		opaque:  pa.A == 1 && pb.A == 1 && pc.A == 1,
	})
}

// markUnoccluded 借助meshBVH剪枝标记全部严格不被更晚三角形内部重叠的三角形，供扫描线沿X增量步进免查BVH
// 入参: b 可选预算跟踪器用于响应取消
// 返回: error 取消错误
func (b *meshBVH) markUnoccluded(bd *budget) error {
	n := len(b.tris)
	if n == 0 {
		return nil
	}
	b.tris[n-1].unoccluded = true
	if n == 1 {
		return nil
	}
	for i := range n - 1 {
		if bd != nil && i&63 == 0 {
			if err := bd.checkContext(); err != nil {
				return err
			}
		}
		ti := &b.tris[i]
		if !b.hasLaterOverlap(i, ti) {
			ti.unoccluded = true
		}
	}
	return nil
}

// hasLaterOverlap 检查是否存在绘制序号大于idx且与目标三角形有严格内部重叠的三角形
// 入参: idx 当前三角形序号, t 目标三角形指针
// 返回: bool 是否存在更晚重叠三角形
func (b *meshBVH) hasLaterOverlap(idx int, t *meshTriAccel) bool {
	if len(b.nodes) > 0 {
		return b.hasLaterOverlapNode(0, 0, len(b.tris), idx, t)
	}
	for j := idx + 1; j < len(b.tris); j++ {
		if meshTriStrictOverlap(t, &b.tris[j]) {
			return true
		}
	}
	return false
}

// hasLaterOverlapNode 在BVH中仅遍历包含序号大于idx的子树以检测严格三角形内部重叠
// 入参: index 节点索引, first 起始序号, end 结束序号, idx 当前三角形序号, t 目标三角形指针
// 返回: bool 是否存在更晚重叠三角形
func (b *meshBVH) hasLaterOverlapNode(index, first, end, idx int, t *meshTriAccel) bool {
	if end-1 <= idx {
		return false
	}
	node := b.nodes[index]
	if t.maxX <= node.minX || t.minX >= node.maxX || t.maxY <= node.minY || t.minY >= node.maxY {
		return false
	}
	if end-first <= 8 {
		start := max(first, idx+1)
		for j := start; j < end; j++ {
			if meshTriStrictOverlap(t, &b.tris[j]) {
				return true
			}
		}
		return false
	}
	mid := first + (end-first)/2
	if b.hasLaterOverlapNode(node.right, mid, end, idx, t) {
		return true
	}
	return b.hasLaterOverlapNode(index+1, first, mid, idx, t)
}

// buildNode 按绘制顺序递归构建保序BVH节点并对叶节点包围盒执行ULP外扩
// 入参: first 起始三角形索引, end 结束三角形索引
// 返回: int 当前节点索引
func (b *meshBVH) buildNode(first, end int) int {
	index := len(b.nodes)
	b.nodes = append(b.nodes, meshBVHNode{})
	if end-first <= 8 {
		node := meshBVHNode{minX: math.Inf(1), minY: math.Inf(1), maxX: math.Inf(-1), maxY: math.Inf(-1)}
		for i := first; i < end; i++ {
			t := &b.tris[i]
			node.minX = min(node.minX, t.minX)
			node.minY = min(node.minY, t.minY)
			node.maxX = max(node.maxX, t.maxX)
			node.maxY = max(node.maxY, t.maxY)
		}
		if !math.IsInf(node.minX, 0) && !math.IsInf(node.minY, 0) && !math.IsInf(node.maxX, 0) && !math.IsInf(node.maxY, 0) {
			dx := 2e-6*(node.maxX-node.minX) + 1e-12*max(math.Abs(node.minX), math.Abs(node.maxX))
			dy := 2e-6*(node.maxY-node.minY) + 1e-12*max(math.Abs(node.minY), math.Abs(node.maxY))
			node.minX = math.Nextafter(node.minX-dx, math.Inf(-1))
			node.maxX = math.Nextafter(node.maxX+dx, math.Inf(1))
			node.minY = math.Nextafter(node.minY-dy, math.Inf(-1))
			node.maxY = math.Nextafter(node.maxY+dy, math.Inf(1))
		}
		b.nodes[index] = node
		return index
	}
	mid := first + (end-first)/2
	left := b.buildNode(first, mid)
	right := b.buildNode(mid, end)
	ln, rn := b.nodes[left], b.nodes[right]
	b.nodes[index] = meshBVHNode{
		minX:  min(ln.minX, rn.minX),
		minY:  min(ln.minY, rn.minY),
		maxX:  max(ln.maxX, rn.maxX),
		maxY:  max(ln.maxY, rn.maxY),
		right: right,
	}
	return index
}

// sample 在只读网格加速结构中按后画覆盖先画顺序采样局部坐标颜色
// 入参: pt 局部坐标
// 返回: Color 采样颜色, bool 是否命中三角形或背景
func (b *meshBVH) sample(pt Point) (Color, bool) {
	if b == nil {
		return Transparent, false
	}
	if len(b.nodes) > 0 {
		if col, ok := b.sampleNode(0, 0, len(b.tris), pt.X, pt.Y); ok {
			return col, true
		}
	} else {
		for i := len(b.tris) - 1; i >= 0; i-- {
			if col, ok := b.tris[i].sample(pt.X, pt.Y); ok {
				return col, true
			}
		}
	}
	if b.bg != nil {
		return *b.bg, true
	}
	return Transparent, false
}

// sampleNode 优先遍历右子树（后绘制区域）并在包围盒外剪枝整组三角形
// 入参: index 节点索引, first 起始三角形, end 结束三角形, x 横坐标, y 纵坐标
// 返回: Color 采样颜色, bool 是否命中
func (b *meshBVH) sampleNode(index, first, end int, x, y float64) (Color, bool) {
	node := b.nodes[index]
	if x < node.minX || x > node.maxX || y < node.minY || y > node.maxY {
		return Transparent, false
	}
	if end-first <= 8 {
		for i := end - 1; i >= first; i-- {
			if col, ok := b.tris[i].sample(x, y); ok {
				return col, true
			}
		}
		return Transparent, false
	}
	mid := first + (end-first)/2
	if col, ok := b.sampleNode(node.right, mid, end, x, y); ok {
		return col, true
	}
	return b.sampleNode(index+1, first, mid, x, y)
}

// sampleWithTri 采样局部坐标颜色并返回命中的三角形指针与重心坐标以支持扫描线增量步进
// 入参: x 横坐标, y 纵坐标
// 返回: *meshTriAccel 命中三角形(背景或未命中为nil), float64 重心u, float64 重心v, Color 采样颜色, bool 是否命中
func (b *meshBVH) sampleWithTri(x, y float64) (*meshTriAccel, float64, float64, Color, bool) {
	if b == nil {
		return nil, 0, 0, Transparent, false
	}
	if len(b.nodes) > 0 {
		if tri, u, v, col, ok := b.sampleNodeWithTri(0, 0, len(b.tris), x, y); ok {
			return tri, u, v, col, true
		}
	} else {
		for i := len(b.tris) - 1; i >= 0; i-- {
			if u, v, col, ok := b.tris[i].sampleBary(x, y); ok {
				return &b.tris[i], u, v, col, true
			}
		}
	}
	if b.bg != nil {
		return nil, 0, 0, *b.bg, true
	}
	return nil, 0, 0, Transparent, false
}

// sampleNodeWithTri 在BVH中按后画覆盖先画顺序查找命中三角形并返回其指针与重心坐标
// 入参: index 节点索引, first 起始三角形, end 结束三角形, x 横坐标, y 纵坐标
// 返回: *meshTriAccel 命中三角形, float64 重心u, float64 重心v, Color 采样颜色, bool 是否命中
func (b *meshBVH) sampleNodeWithTri(index, first, end int, x, y float64) (*meshTriAccel, float64, float64, Color, bool) {
	node := b.nodes[index]
	if x < node.minX || x > node.maxX || y < node.minY || y > node.maxY {
		return nil, 0, 0, Transparent, false
	}
	if end-first <= 8 {
		for i := end - 1; i >= first; i-- {
			if u, v, col, ok := b.tris[i].sampleBary(x, y); ok {
				return &b.tris[i], u, v, col, true
			}
		}
		return nil, 0, 0, Transparent, false
	}
	mid := first + (end-first)/2
	if tri, u, v, col, ok := b.sampleNodeWithTri(node.right, mid, end, x, y); ok {
		return tri, u, v, col, true
	}
	return b.sampleNodeWithTri(index+1, first, mid, x, y)
}

// sampleWithTriPremul 采样局部坐标预乘颜色并返回命中的三角形索引、指针与重心坐标，采用无递归显式栈BVH遍历免除调用开销
// 入参: x 横坐标, y 纵坐标
// 返回: int 命中三角形索引(-1表示背景或未命中), *meshTriAccel 命中三角形, float64 重心u, float64 重心v, Color 预乘颜色, bool 是否命中
func (b *meshBVH) sampleWithTriPremul(x, y float64) (int, *meshTriAccel, float64, float64, Color, bool) {
	if b == nil {
		return -1, nil, 0, 0, Transparent, false
	}
	n := len(b.tris)
	if len(b.nodes) > 0 {
		type stackItem struct {
			index int
			first int
			end   int
		}
		var stack [64]stackItem
		sp := 1
		stack[0] = stackItem{index: 0, first: 0, end: n}
		for sp > 0 {
			sp--
			it := stack[sp]
			node := b.nodes[it.index]
			if x < node.minX || x > node.maxX || y < node.minY || y > node.maxY {
				continue
			}
			if it.end-it.first <= 8 {
				for i := it.end - 1; i >= it.first; i-- {
					if u, v, pm, ok := b.tris[i].sampleBaryPremul(x, y); ok {
						return i, &b.tris[i], u, v, pm, true
					}
				}
				continue
			}
			mid := it.first + (it.end-it.first)/2
			stack[sp] = stackItem{index: it.index + 1, first: it.first, end: mid}
			sp++
			stack[sp] = stackItem{index: node.right, first: mid, end: it.end}
			sp++
		}
	} else {
		for i := n - 1; i >= 0; i-- {
			if u, v, pm, ok := b.tris[i].sampleBaryPremul(x, y); ok {
				return i, &b.tris[i], u, v, pm, true
			}
		}
	}
	if b.bg != nil {
		return -1, nil, 0, 0, b.bg.Premul(), true
	}
	return -1, nil, 0, 0, Transparent, false
}

// stepPremulRGBA8 沿扫描线推进一像素并直接输出打包预乘RGBA8像素，离开当前三角形时优先探测相邻未遮挡三角形免查BVH
// 入参: x 当前局部X, y 当前局部Y
// 返回: uint32 打包预乘RGBA8像素, bool 是否命中
func (c *meshSpanCursor) stepPremulRGBA8(x, y float64) (uint32, bool) {
	if c.active {
		u := c.u + c.du
		v := c.v + c.dv
		if u > 1e-6 && v > 1e-6 && u+v < 1-1e-6 {
			c.u = u
			c.v = v
			t := c.tri
			fu, fv := float32(u), float32(v)
			if t.opaque {
				r := uint32(clampByte32((t.cc.R + t.dCa.R*fu + t.dCb.R*fv) * 255))
				g := uint32(clampByte32((t.cc.G + t.dCa.G*fu + t.dCb.G*fv) * 255))
				b := uint32(clampByte32((t.cc.B + t.dCa.B*fu + t.dCb.B*fv) * 255))
				return r | g<<8 | b<<16 | 0xFF000000, true
			}
			pm := Color{
				R: t.cc.R + t.dCa.R*fu + t.dCb.R*fv,
				G: t.cc.G + t.dCa.G*fu + t.dCb.G*fv,
				B: t.cc.B + t.dCa.B*fu + t.dCb.B*fv,
				A: t.cc.A + t.dCa.A*fu + t.dCb.A*fv,
			}
			return packPremulColorRGBA8(pm), true
		}
		c.active = false
	}
	if c.tri != nil {
		tris := c.bvh.tris
		n := len(tris)
		for _, off := range [3]int{1, 2, -1} {
			ni := c.triIdx + off
			if ni >= 0 && ni < n && tris[ni].unoccluded {
				nt := &tris[ni]
				if u, v, pm, ok := nt.sampleBaryPremul(x, y); ok && u > 1e-6 && v > 1e-6 && u+v < 1-1e-6 {
					c.tri = nt
					c.triIdx = ni
					c.u = u
					c.v = v
					c.du = nt.uX*c.dx + nt.uY*c.dy
					c.dv = nt.vX*c.dx + nt.vY*c.dy
					c.active = true
					return packPremulColorRGBA8(pm), true
				}
			}
		}
	}
	idx, tri, u, v, pm, ok := c.bvh.sampleWithTriPremul(x, y)
	if ok && tri != nil && tri.unoccluded {
		c.tri = tri
		c.triIdx = idx
		c.u = u
		c.v = v
		c.du = tri.uX*c.dx + tri.uY*c.dy
		c.dv = tri.vX*c.dx + tri.vY*c.dy
		c.active = true
	}
	if !ok {
		return 0, false
	}
	return packPremulColorRGBA8(pm), true
}

// activeLinearRun 计算当前未遮挡三角形沿X连续内部像素长度并输出255缩放线性差分起点与步长，供SIMD批量写出
// 入参: maxCount 剩余最大像素数
// 返回: int 连续内部像素数, float32 起点r0, float32 起点g0, float32 起点b0, float32 起点a0, float32 步长dr, float32 步长dg, float32 步长db, float32 步长da, bool 是否全不透明
func (c *meshSpanCursor) activeLinearRun(maxCount int) (int, float32, float32, float32, float32, float32, float32, float32, float32, bool) {
	if !c.active || maxCount <= 0 {
		return 0, 0, 0, 0, 0, 0, 0, 0, 0, false
	}
	du, dv := c.du, c.dv
	u1, v1 := c.u+du, c.v+dv
	if !(u1 > 1e-6 && v1 > 1e-6 && u1+v1 < 1-1e-6) {
		c.active = false
		return 0, 0, 0, 0, 0, 0, 0, 0, 0, false
	}
	maxK := maxCount - 1
	if du < -1e-15 {
		if k := int((u1 - 1e-6) / (-du)); k < maxK {
			maxK = k
		}
	}
	if dv < -1e-15 {
		if k := int((v1 - 1e-6) / (-dv)); k < maxK {
			maxK = k
		}
	}
	if duv := du + dv; duv > 1e-15 {
		if k := int((1 - 1e-6 - (u1 + v1)) / duv); k < maxK {
			maxK = k
		}
	}
	if maxK < 0 {
		maxK = 0
	}
	for maxK > 0 {
		ue := u1 + float64(maxK)*du
		ve := v1 + float64(maxK)*dv
		if ue > 1e-6 && ve > 1e-6 && ue+ve < 1-1e-6 {
			break
		}
		maxK--
	}
	run := maxK + 1
	t := c.tri
	fu, fv := float32(u1), float32(v1)
	fdu, fdv := float32(du), float32(dv)
	r0 := (t.cc.R + t.dCa.R*fu + t.dCb.R*fv) * 255
	g0 := (t.cc.G + t.dCa.G*fu + t.dCb.G*fv) * 255
	b0 := (t.cc.B + t.dCa.B*fu + t.dCb.B*fv) * 255
	dr := (t.dCa.R*fdu + t.dCb.R*fdv) * 255
	dg := (t.dCa.G*fdu + t.dCb.G*fdv) * 255
	db := (t.dCa.B*fdu + t.dCb.B*fdv) * 255
	var a0, da float32
	if t.opaque {
		a0 = 255
	} else {
		a0 = (t.cc.A + t.dCa.A*fu + t.dCb.A*fv) * 255
		da = (t.dCa.A*fdu + t.dCb.A*fdv) * 255
	}
	c.u = u1 + float64(maxK)*du
	c.v = v1 + float64(maxK)*dv
	return run, r0, g0, b0, a0, dr, dg, db, da, t.opaque
}

// sampleBaryPremul 计算单个三角形的重心坐标(u,v)与预乘空间插值颜色，免除反预乘除法
// 入参: x 横坐标, y 纵坐标
// 返回: float64 重心u, float64 重心v, Color 预乘颜色, bool 是否位于三角形内
func (t *meshTriAccel) sampleBaryPremul(x, y float64) (float64, float64, Color, bool) {
	if x < t.padMinX || x > t.padMaxX || y < t.padMinY || y > t.padMaxY {
		return 0, 0, Transparent, false
	}
	dx, dy := x-t.cx, y-t.cy
	u := t.uX*dx + t.uY*dy
	if u < -1e-6 {
		return 0, 0, Transparent, false
	}
	v := t.vX*dx + t.vY*dy
	if v < -1e-6 {
		return 0, 0, Transparent, false
	}
	w := 1 - u - v
	if w < -1e-6 {
		return 0, 0, Transparent, false
	}
	if u >= 0 && v >= 0 && w >= 0 {
		fu, fv := float32(u), float32(v)
		return u, v, Color{
			R: t.cc.R + t.dCa.R*fu + t.dCb.R*fv,
			G: t.cc.G + t.dCa.G*fu + t.dCb.G*fv,
			B: t.cc.B + t.dCa.B*fu + t.dCb.B*fv,
			A: t.cc.A + t.dCa.A*fu + t.dCb.A*fv,
		}, true
	}
	fu, fv, fw := float32(max(u, 0)), float32(max(v, 0)), float32(max(w, 0))
	sum := fu + fv + fw
	if sum <= 0 {
		return 0, 0, Transparent, false
	}
	inv := 1 / sum
	fu, fv, fw = fu*inv, fv*inv, fw*inv
	return u, v, Color{
		R: t.ca.R*fu + t.cb.R*fv + t.cc.R*fw,
		G: t.ca.G*fu + t.cb.G*fv + t.cc.G*fw,
		B: t.ca.B*fu + t.cb.B*fv + t.cc.B*fw,
		A: t.ca.A*fu + t.cb.A*fv + t.cc.A*fw,
	}, true
}

// step 推进一像素并在未遮挡三角形内部以纯加法线性增量求值颜色，离开内部时平滑回退至BVH查询
// 入参: x 当前局部X, y 当前局部Y
// 返回: Color 采样颜色, bool 是否命中
func (c *meshSpanCursor) step(x, y float64) (Color, bool) {
	if c.active {
		u := c.u + c.du
		v := c.v + c.dv
		if u > 1e-6 && v > 1e-6 && u+v < 1-1e-6 {
			c.u = u
			c.v = v
			t := c.tri
			fu, fv := float32(u), float32(v)
			pm := Color{
				R: t.cc.R + t.dCa.R*fu + t.dCb.R*fv,
				G: t.cc.G + t.dCa.G*fu + t.dCb.G*fv,
				B: t.cc.B + t.dCa.B*fu + t.dCb.B*fv,
				A: t.cc.A + t.dCa.A*fu + t.dCb.A*fv,
			}
			if t.opaque {
				return pm, true
			}
			return unpremulColor(pm), true
		}
		c.active = false
	}
	tri, u, v, col, ok := c.bvh.sampleWithTri(x, y)
	if ok && tri != nil && tri.unoccluded {
		c.tri = tri
		c.u = u
		c.v = v
		c.du = tri.uX*c.dx + tri.uY*c.dy
		c.dv = tri.vX*c.dx + tri.vY*c.dy
		c.active = true
	}
	return col, ok
}

// sample 使用预计算外扩包围盒、重心系数与预乘差分颜色无除法判定并插值单个三角形颜色
// 入参: x 横坐标, y 纵坐标
// 返回: Color 采样颜色, bool 是否位于三角形内
func (t *meshTriAccel) sample(x, y float64) (Color, bool) {
	_, _, col, ok := t.sampleBary(x, y)
	return col, ok
}

// sampleBary 计算单个三角形的重心坐标(u,v)与预乘空间插值后的非预乘颜色
// 入参: x 横坐标, y 纵坐标
// 返回: float64 重心u, float64 重心v, Color 采样颜色, bool 是否位于三角形内
func (t *meshTriAccel) sampleBary(x, y float64) (float64, float64, Color, bool) {
	if x < t.padMinX || x > t.padMaxX || y < t.padMinY || y > t.padMaxY {
		return 0, 0, Transparent, false
	}
	dx, dy := x-t.cx, y-t.cy
	u := t.uX*dx + t.uY*dy
	if u < -1e-6 {
		return 0, 0, Transparent, false
	}
	v := t.vX*dx + t.vY*dy
	if v < -1e-6 {
		return 0, 0, Transparent, false
	}
	w := 1 - u - v
	if w < -1e-6 {
		return 0, 0, Transparent, false
	}
	if u >= 0 && v >= 0 && w >= 0 {
		fu, fv := float32(u), float32(v)
		pm := Color{
			R: t.cc.R + t.dCa.R*fu + t.dCb.R*fv,
			G: t.cc.G + t.dCa.G*fu + t.dCb.G*fv,
			B: t.cc.B + t.dCa.B*fu + t.dCb.B*fv,
			A: t.cc.A + t.dCa.A*fu + t.dCb.A*fv,
		}
		if t.opaque {
			return u, v, pm, true
		}
		return u, v, unpremulColor(pm), true
	}
	fu, fv, fw := float32(max(u, 0)), float32(max(v, 0)), float32(max(w, 0))
	sum := fu + fv + fw
	if sum <= 0 {
		return 0, 0, Transparent, false
	}
	inv := 1 / sum
	fu, fv, fw = fu*inv, fv*inv, fw*inv
	pm := Color{
		R: t.ca.R*fu + t.cb.R*fv + t.cc.R*fw,
		G: t.ca.G*fu + t.cb.G*fv + t.cc.G*fw,
		B: t.ca.B*fu + t.cb.B*fv + t.cc.B*fw,
		A: t.ca.A*fu + t.cb.A*fv + t.cc.A*fw,
	}
	if t.opaque {
		return u, v, pm, true
	}
	return u, v, unpremulColor(pm), true
}
