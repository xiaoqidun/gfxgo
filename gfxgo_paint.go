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

import (
	"cmp"
	"math"
	"slices"
)

// PaintKind 定义统一着色器类型
type PaintKind uint8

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

// SpreadMode 定义渐变与平铺超出[0,1]区间的延展策略
type SpreadMode uint8

// 延展模式枚举
const (
	SpreadPad SpreadMode = iota
	SpreadReflect
	SpreadRepeat
	SpreadNone
)

// GradientInterpolation 定义渐变色标插值所采用的色彩空间
type GradientInterpolation uint8

// 渐变插值空间枚举
const (
	GradientInterpSRGB GradientInterpolation = iota
	GradientInterpLinear
	GradientInterpOklab
)

// ColorStop 表示渐变在归一化位置处的颜色停止点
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

// GradientSpec 描述线性、双圆径向、扫描角（Sweep）或函数采样渐变参数
type GradientSpec struct {
	Start, End  Point
	R0, R1      float64
	StartAngle  float64
	EndAngle    float64
	Stops       []ColorStop
	Spread      SpreadMode
	ExtendStart bool
	ExtendEnd   bool
	Interp      GradientInterpolation
	Matrix      Matrix
	Sample      func(t float64) Color
}

// MeshSpec 描述三角高洛德网格渐变参数
type MeshSpec struct {
	Triangles  []MeshTriangle
	Background *Color
	Matrix     Matrix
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
			ExtendStart: true,
			ExtendEnd:   true,
			Matrix:      Identity(),
		},
	}
}

// MeshGradient 构造三角高洛德网格渐变着色器
// 入参: triangles 三角面列表, bg 可选背景色
// 返回: Paint 网格渐变着色器
func MeshGradient(triangles []MeshTriangle, bg *Color) Paint {
	cp := make([]MeshTriangle, len(triangles))
	copy(cp, triangles)
	return Paint{Kind: PaintMesh, Mesh: &MeshSpec{Triangles: cp, Background: bg, Matrix: Identity()}}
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
		val, ok := solveTwoCircleRadial(g.Start, g.R0, g.End, g.R1, pt)
		if !ok {
			return Transparent, false
		}
		t = val
	case PaintSweep:
		span := g.EndAngle - g.StartAngle
		if math.Abs(span) <= 1e-12 {
			return Transparent, false
		}
		ang := math.Atan2(pt.Y-g.Start.Y, pt.X-g.Start.X) - g.StartAngle
		ang = math.Mod(ang, 2*math.Pi)
		if ang < 0 {
			ang += 2 * math.Pi
		}
		t = ang / span
	default:
		return Transparent, false
	}
	t, ok := applySpread(t, g.Spread, g.ExtendStart, g.ExtendEnd)
	if !ok {
		return Transparent, false
	}
	return evalGradientColor(g, t), true
}

// solveTwoCircleRadial 求解双圆径向渐变最大合法非负半径参数t
// 入参: c0 起始圆心, r0 起始半径, c1 终止圆心, r1 终止半径, p 查询点
// 返回: float64 渐变参数t, bool 是否有解
func solveTwoCircleRadial(c0 Point, r0 float64, c1 Point, r1 float64, p Point) (float64, bool) {
	dx, dy, dr := c1.X-c0.X, c1.Y-c0.Y, r1-r0
	px, py := p.X-c0.X, p.Y-c0.Y
	a := dx*dx + dy*dy - dr*dr
	b := -2 * (px*dx + py*dy + r0*dr)
	c := px*px + py*py - r0*r0
	if math.Abs(a) <= 1e-12 {
		if math.Abs(b) <= 1e-12 {
			return 0, false
		}
		t := -c / b
		return t, r0+t*dr >= -1e-9
	}
	disc := b*b - 4*a*c
	if disc < 0 {
		return 0, false
	}
	sq := math.Sqrt(disc)
	t1 := (-b + sq) / (2 * a)
	t2 := (-b - sq) / (2 * a)
	if t1 < t2 {
		t1, t2 = t2, t1
	}
	if r0+t1*dr >= -1e-9 {
		return t1, true
	}
	if r0+t2*dr >= -1e-9 {
		return t2, true
	}
	return 0, false
}

// applySpread 按延展策略将参数t映射回[0,1]，超界且不延展时返回false
// 入参: t 原始参数, mode 延展模式, extStart 起点延展, extEnd 终点延展
// 返回: float64 映射参数, bool 是否有效
func applySpread(t float64, mode SpreadMode, extStart, extEnd bool) (float64, bool) {
	if math.IsNaN(t) || math.IsInf(t, 0) {
		return 0, false
	}
	switch mode {
	case SpreadRepeat:
		t = t - math.Floor(t)
		return t, true
	case SpreadReflect:
		t = math.Mod(math.Abs(t), 2)
		if t > 1 {
			t = 2 - t
		}
		return t, true
	default:
		if t < 0 {
			if !extStart {
				return 0, false
			}
			return 0, true
		}
		if t > 1 {
			if !extEnd {
				return 0, false
			}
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
	case GradientInterpOklab:
		return s0.Color.LerpOklab(s1.Color, f)
	case GradientInterpLinear:
		l0 := SRGB().ToLinear(s0.Color)
		l1 := SRGB().ToLinear(s1.Color)
		return SRGB().FromLinear(l0.Lerp(l1, f))
	default:
		return s0.Color.Lerp(s1.Color, f)
	}
}

// sampleMeshAt 在网格局部坐标处执行重心插值采样
// 入参: m 网格渐变参数, pt 局部坐标
// 返回: Color 采样颜色, bool 是否命中网格或背景
func sampleMeshAt(m *MeshSpec, pt Point) (Color, bool) {
	if m == nil {
		return Transparent, false
	}
	for i := len(m.Triangles) - 1; i >= 0; i-- {
		tri := m.Triangles[i]
		v0 := tri.B.Pos.Sub(tri.A.Pos)
		v1 := tri.C.Pos.Sub(tri.A.Pos)
		den := v0.Cross(v1)
		if math.Abs(den) <= 1e-12 {
			continue
		}
		v2 := pt.Sub(tri.A.Pos)
		u := v2.Cross(v1) / den
		v := v0.Cross(v2) / den
		w := 1 - u - v
		if u >= -1e-6 && v >= -1e-6 && w >= -1e-6 {
			fu, fv, fw := float32(max(u, 0)), float32(max(v, 0)), float32(max(w, 0))
			sum := fu + fv + fw
			if sum <= 0 {
				continue
			}
			inv := 1 / sum
			fu, fv, fw = fu*inv, fv*inv, fw*inv
			a := tri.A.Color.A*fw + tri.B.Color.A*fu + tri.C.Color.A*fv
			return Color{
				R: tri.A.Color.R*fw + tri.B.Color.R*fu + tri.C.Color.R*fv,
				G: tri.A.Color.G*fw + tri.B.Color.G*fu + tri.C.Color.G*fv,
				B: tri.A.Color.B*fw + tri.B.Color.B*fu + tri.C.Color.B*fv,
				A: a,
			}, true
		}
	}
	if m.Background != nil {
		return *m.Background, true
	}
	return Transparent, false
}
