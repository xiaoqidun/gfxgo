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

import "math"

// Point 表示二维浮点坐标或向量
type Point struct {
	X, Y float64
}

// Rect 表示二维轴对齐矩形区域，空矩形满足Max.X<=Min.X或Max.Y<=Min.Y
type Rect struct {
	Min, Max Point
}

// Matrix 表示行主序3x3二维变换矩阵，兼容2x3仿射快路径与透视单应变换
type Matrix [9]float64

// Pt 构造二维坐标点
// 入参: x 横坐标, y 纵坐标
// 返回: Point 坐标点
func Pt(x, y float64) Point {
	return Point{X: x, Y: y}
}

// RectXYWH 按左上坐标与宽高构造规范化矩形
// 入参: x 左边界, y 上边界, w 宽度, h 高度
// 返回: Rect 矩形区域
func RectXYWH(x, y, w, h float64) Rect {
	x0, x1 := x, x+w
	if x1 < x0 {
		x0, x1 = x1, x0
	}
	y0, y1 := y, y+h
	if y1 < y0 {
		y0, y1 = y1, y0
	}
	return Rect{Min: Point{X: x0, Y: y0}, Max: Point{X: x1, Y: y1}}
}

// Identity 返回3x3单位变换矩阵
// 返回: Matrix 单位矩阵
func Identity() Matrix {
	return Matrix{1, 0, 0, 0, 1, 0, 0, 0, 1}
}

// Affine 按标准六参数[a b c d e f]构造仿射变换矩阵
// 入参: a x缩放, b y错切, c x错切, d y缩放, e x平移, f y平移
// 返回: Matrix 仿射矩阵
func Affine(a, b, c, d, e, f float64) Matrix {
	return Matrix{a, c, e, b, d, f, 0, 0, 1}
}

// Translate 构造平移变换矩阵
// 入参: tx 水平平移, ty 垂直平移
// 返回: Matrix 平移矩阵
func Translate(tx, ty float64) Matrix {
	return Matrix{1, 0, tx, 0, 1, ty, 0, 0, 1}
}

// Scale 构造缩放变换矩阵
// 入参: sx 水平缩放, sy 垂直缩放
// 返回: Matrix 缩放矩阵
func Scale(sx, sy float64) Matrix {
	return Matrix{sx, 0, 0, 0, sy, 0, 0, 0, 1}
}

// Rotate 构造绕原点顺时针旋转（Y轴向下）弧度变换矩阵
// 入参: rad 旋转弧度
// 返回: Matrix 旋转矩阵
func Rotate(rad float64) Matrix {
	s, c := math.Sincos(rad)
	return Matrix{c, -s, 0, s, c, 0, 0, 0, 1}
}

// Skew 构造错切变换矩阵
// 入参: sx 水平错切正切值, sy 垂直错切正切值
// 返回: Matrix 错切矩阵
func Skew(sx, sy float64) Matrix {
	return Matrix{1, sx, 0, sy, 1, 0, 0, 0, 1}
}

// QuadToQuad 通过坐标归一化与单位正方形中转闭式解求解将源四边形映射到目标四边形的8自由度透视单应矩阵
// 入参: src 源四边形四顶点, dst 目标四边形四顶点
// 返回: Matrix 单应变换矩阵, bool 是否存在非奇异解
func QuadToQuad(src, dst [4]Point) (Matrix, bool) {
	sNorm, s0, sScale, ok := normalizeQuadPoints(src)
	if !ok {
		return Matrix{}, false
	}
	dNorm, d0, dScale, ok := normalizeQuadPoints(dst)
	if !ok {
		return Matrix{}, false
	}
	ms, ok := quadFromUnitSquare(sNorm)
	if !ok {
		return Matrix{}, false
	}
	md, ok := quadFromUnitSquare(dNorm)
	if !ok {
		return Matrix{}, false
	}
	detS := ms[0]*ms[4] - ms[1]*ms[3]
	if !(math.Abs(detS) > 1e-12) {
		return Matrix{}, false
	}
	invDetS := 1.0 / detS
	si0, si1 := ms[4]*invDetS, -ms[1]*invDetS
	si3, si4 := -ms[3]*invDetS, ms[0]*invDetS
	si6 := (ms[3]*ms[7] - ms[4]*ms[6]) * invDetS
	si7 := (ms[1]*ms[6] - ms[0]*ms[7]) * invDetS
	hn := Matrix{
		md[0]*si0 + md[1]*si3, md[0]*si1 + md[1]*si4, 0,
		md[3]*si0 + md[4]*si3, md[3]*si1 + md[4]*si4, 0,
		md[6]*si0 + md[7]*si3 + si6, md[6]*si1 + md[7]*si4 + si7, 1,
	}
	if !(math.Abs(hn[0]*hn[4]-hn[1]*hn[3]) > 1e-12) {
		return Matrix{}, false
	}
	for i := 1; i < 4; i++ {
		if math.Abs(hn[6]*sNorm[i].X+hn[7]*sNorm[i].Y+1) <= 1e-10 {
			return Matrix{}, false
		}
	}
	if math.Abs(hn[6]) <= 1e-12 && math.Abs(hn[7]) <= 1e-12 {
		hn[6], hn[7] = 0, 0
	}
	invS := 1.0 / sScale
	r := dScale * invS
	gS, kS := hn[6]*invS, hn[7]*invS
	w0 := 1.0 - (gS*s0.X + kS*s0.Y)
	h := Matrix{
		hn[0]*r + d0.X*gS, hn[1]*r + d0.X*kS, d0.X*w0 - (hn[0]*s0.X+hn[1]*s0.Y)*r,
		hn[3]*r + d0.Y*gS, hn[4]*r + d0.Y*kS, d0.Y*w0 - (hn[3]*s0.X+hn[4]*s0.Y)*r,
		gS, kS, w0,
	}
	if !h.Finite() {
		return Matrix{}, false
	}
	if !h.IsAffine() {
		if math.Abs(h[8]) > 1e-12 {
			inv := 1.0 / h[8]
			for i := range 8 {
				h[i] *= inv
			}
			h[8] = 1
		} else {
			maxAbs := 0.0
			for _, v := range h {
				maxAbs = max(maxAbs, math.Abs(v))
			}
			if !(maxAbs > 1e-18) {
				return Matrix{}, false
			}
			inv := 1.0 / maxAbs
			for i := range h {
				h[i] *= inv
			}
		}
		for i := range 4 {
			if math.Abs(h[6]*src[i].X+h[7]*src[i].Y+h[8]) <= 1e-18 {
				return Matrix{}, false
			}
		}
	}
	return h, true
}

// normalizeQuadPoints 将四边形首点平移至原点并按最大跨度缩放到单位尺度，同时检验任意三点非共线
// 入参: pts 四边形顶点数组
// 返回: [4]Point 归一化顶点, Point 原始首点, float64 归一化尺度, bool 顶点是否合法且无三点共线
func normalizeQuadPoints(pts [4]Point) ([4]Point, Point, float64, bool) {
	for i := range 4 {
		if !pts[i].Finite() {
			return [4]Point{}, Point{}, 0, false
		}
	}
	p0 := pts[0]
	scale := 0.0
	for i := 1; i < 4; i++ {
		scale = max(scale, math.Abs(pts[i].X-p0.X))
		scale = max(scale, math.Abs(pts[i].Y-p0.Y))
	}
	if !(scale > 1e-12) || scale-scale != 0 {
		return [4]Point{}, Point{}, 0, false
	}
	inv := 1.0 / scale
	var norm [4]Point
	for i := 1; i < 4; i++ {
		norm[i] = Point{X: (pts[i].X - p0.X) * inv, Y: (pts[i].Y - p0.Y) * inv}
	}
	triples := [4][3]int{{0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}}
	for _, t := range triples {
		a, b, c := norm[t[0]], norm[t[1]], norm[t[2]]
		cross := (b.X-a.X)*(c.Y-a.Y) - (b.Y-a.Y)*(c.X-a.X)
		if math.Abs(cross) <= 1e-11 {
			return [4]Point{}, Point{}, 0, false
		}
	}
	return norm, p0, scale, true
}

// quadFromUnitSquare 计算将单位正方形映射到首点在原点的归一化四边形的闭式单应矩阵
// 入参: q 首点在原点的归一化四边形四顶点
// 返回: Matrix 闭式单应矩阵, bool 是否非奇异
func quadFromUnitSquare(q [4]Point) (Matrix, bool) {
	x1, y1 := q[1].X, q[1].Y
	x2, y2 := q[2].X, q[2].Y
	x3, y3 := q[3].X, q[3].Y
	dx1, dy1 := x1-x2, y1-y2
	dx2, dy2 := x3-x2, y3-y2
	det := dx1*dy2 - dy1*dx2
	if !(math.Abs(det) > 1e-12) {
		return Matrix{}, false
	}
	dx3, dy3 := x2-x1-x3, y2-y1-y3
	invDet := 1.0 / det
	g := (dx3*dy2 - dy3*dx2) * invDet
	h := (dx1*dy3 - dy1*dx3) * invDet
	return Matrix{x1 * (1 + g), x3 * (1 + h), 0, y1 * (1 + g), y3 * (1 + h), 0, g, h, 1}, true
}

// normalizeMatrix 将未初始化零值矩阵归整为单位矩阵
// 入参: m 原始矩阵
// 返回: Matrix 归整矩阵
func normalizeMatrix(m Matrix) Matrix {
	if m.IsZero() {
		return Identity()
	}
	return m
}

// Add 返回两点向量和
// 入参: q 另一坐标点
// 返回: Point 相加结果
func (p Point) Add(q Point) Point {
	return Point{X: p.X + q.X, Y: p.Y + q.Y}
}

// Sub 返回两点向量差
// 入参: q 减数坐标点
// 返回: Point 相减结果
func (p Point) Sub(q Point) Point {
	return Point{X: p.X - q.X, Y: p.Y - q.Y}
}

// Scale 按标量缩放向量
// 入参: s 缩放系数
// 返回: Point 缩放结果
func (p Point) Scale(s float64) Point {
	return Point{X: p.X * s, Y: p.Y * s}
}

// Dot 返回两向量点积
// 入参: q 另一向量
// 返回: float64 点积结果
func (p Point) Dot(q Point) float64 {
	return p.X*q.X + p.Y*q.Y
}

// Cross 返回二维向量叉积标量
// 入参: q 另一向量
// 返回: float64 叉积结果
func (p Point) Cross(q Point) float64 {
	return p.X*q.Y - p.Y*q.X
}

// Len 返回向量欧氏长度
// 返回: float64 长度
func (p Point) Len() float64 {
	return math.Hypot(p.X, p.Y)
}

// LenSq 返回向量长度平方
// 返回: float64 长度平方
func (p Point) LenSq() float64 {
	return p.X*p.X + p.Y*p.Y
}

// Norm 返回单位方向向量，零向量返回原点
// 返回: Point 单位向量
func (p Point) Norm() Point {
	ax, ay := math.Abs(p.X), math.Abs(p.Y)
	if ax < 1e150 && ay < 1e150 {
		sq := p.X*p.X + p.Y*p.Y
		if sq > DefaultEpsilon*DefaultEpsilon {
			inv := 1.0 / math.Sqrt(sq)
			return Point{X: p.X * inv, Y: p.Y * inv}
		}
		return Point{}
	}
	l := math.Hypot(p.X, p.Y)
	if !(l > DefaultEpsilon && l-l == 0) {
		return Point{}
	}
	return Point{X: p.X / l, Y: p.Y / l}
}

// Lerp 按参数t线性插值到目标点
// 入参: q 目标点, t 插值因子
// 返回: Point 插值结果
func (p Point) Lerp(q Point, t float64) Point {
	return Point{X: p.X + (q.X-p.X)*t, Y: p.Y + (q.Y-p.Y)*t}
}

// Dist 返回到目标点的欧氏距离
// 入参: q 目标点
// 返回: float64 距离
func (p Point) Dist(q Point) float64 {
	return math.Hypot(p.X-q.X, p.Y-q.Y)
}

// Finite 判断坐标分量是否均为有限数
// 返回: bool 是否有限
func (p Point) Finite() bool {
	return p.X-p.X == 0 && p.Y-p.Y == 0
}

// Empty 判断矩形是否为空或无效
// 返回: bool 是否为空
func (r Rect) Empty() bool {
	return !r.Min.Finite() || !r.Max.Finite() || r.Max.X <= r.Min.X || r.Max.Y <= r.Min.Y
}

// Width 返回矩形宽度，空矩形返回0
// 返回: float64 宽度
func (r Rect) Width() float64 {
	if !(r.Max.X > r.Min.X) {
		return 0
	}
	return r.Max.X - r.Min.X
}

// Height 返回矩形高度，空矩形返回0
// 返回: float64 高度
func (r Rect) Height() float64 {
	if !(r.Max.Y > r.Min.Y) {
		return 0
	}
	return r.Max.Y - r.Min.Y
}

// Center 返回矩形中心点
// 返回: Point 中心点
func (r Rect) Center() Point {
	return Point{X: 0.5 * (r.Min.X + r.Max.X), Y: 0.5 * (r.Min.Y + r.Max.Y)}
}

// Contains 判断坐标点是否位于矩形闭区间内
// 入参: p 目标坐标点
// 返回: bool 是否包含
func (r Rect) Contains(p Point) bool {
	return !r.Empty() && p.X >= r.Min.X && p.X <= r.Max.X && p.Y >= r.Min.Y && p.Y <= r.Max.Y
}

// Union 返回包含两个矩形的最小包围矩形
// 入参: o 另一矩形
// 返回: Rect 并集包围盒
func (r Rect) Union(o Rect) Rect {
	if r.Empty() {
		return o
	}
	if o.Empty() {
		return r
	}
	return Rect{
		Min: Point{X: min(r.Min.X, o.Min.X), Y: min(r.Min.Y, o.Min.Y)},
		Max: Point{X: max(r.Max.X, o.Max.X), Y: max(r.Max.Y, o.Max.Y)},
	}
}

// UnionPoint 扩展矩形以包含指定点
// 入参: p 待包含点
// 返回: Rect 扩展后的矩形
func (r Rect) UnionPoint(p Point) Rect {
	if !p.Finite() {
		return r
	}
	if !r.Min.Finite() || !r.Max.Finite() || r.Min.X > r.Max.X || r.Min.Y > r.Max.Y {
		return Rect{Min: p, Max: p}
	}
	return Rect{
		Min: Point{X: min(r.Min.X, p.X), Y: min(r.Min.Y, p.Y)},
		Max: Point{X: max(r.Max.X, p.X), Y: max(r.Max.Y, p.Y)},
	}
}

// Intersect 返回两矩形的交集区域，不相交返回空矩形
// 入参: o 另一矩形
// 返回: Rect 交集矩形
func (r Rect) Intersect(o Rect) Rect {
	if r.Empty() || o.Empty() {
		return Rect{}
	}
	out := Rect{
		Min: Point{X: max(r.Min.X, o.Min.X), Y: max(r.Min.Y, o.Min.Y)},
		Max: Point{X: min(r.Max.X, o.Max.X), Y: min(r.Max.Y, o.Max.Y)},
	}
	if out.Empty() {
		return Rect{}
	}
	return out
}

// Overlaps 判断两矩形是否存在重叠区域
// 入参: o 另一矩形
// 返回: bool 是否重叠
func (r Rect) Overlaps(o Rect) bool {
	return !r.Empty() && !o.Empty() && r.Min.X < o.Max.X && o.Min.X < r.Max.X && r.Min.Y < o.Max.Y && o.Min.Y < r.Max.Y
}

// Expand 按水平与垂直边距向外扩张矩形
// 入参: dx 水平扩张量, dy 垂直扩张量
// 返回: Rect 扩张结果
func (r Rect) Expand(dx, dy float64) Rect {
	if r.Empty() {
		return Rect{}
	}
	return Rect{
		Min: Point{X: r.Min.X - dx, Y: r.Min.Y - dy},
		Max: Point{X: r.Max.X + dx, Y: r.Max.Y + dy},
	}
}

// Transform 返回矩形四个顶点经矩阵变换后的轴对齐包围盒，零值矩阵按单位矩阵处理
// 入参: m 变换矩阵
// 返回: Rect 变换后的包围盒
func (r Rect) Transform(m Matrix) Rect {
	if r.Empty() {
		return Rect{}
	}
	if m.IsIdentity() || m.IsZero() {
		return r
	}
	p0 := m.TransformPoint(r.Min)
	p1 := m.TransformPoint(Point{X: r.Max.X, Y: r.Min.Y})
	p2 := m.TransformPoint(r.Max)
	p3 := m.TransformPoint(Point{X: r.Min.X, Y: r.Max.Y})
	return Rect{
		Min: Point{X: min(min(p0.X, p1.X), min(p2.X, p3.X)), Y: min(min(p0.Y, p1.Y), min(p2.Y, p3.Y))},
		Max: Point{X: max(max(p0.X, p1.X), max(p2.X, p3.X)), Y: max(max(p0.Y, p1.Y), max(p2.Y, p3.Y))},
	}
}

// IsZero 判断矩阵是否为未初始化零值
// 返回: bool 是否全零
func (m Matrix) IsZero() bool {
	return m == (Matrix{})
}

// IsIdentity 判断矩阵是否为单位矩阵
// 返回: bool 是否为单位矩阵
func (m Matrix) IsIdentity() bool {
	return m[0] == 1 && m[1] == 0 && m[2] == 0 && m[3] == 0 && m[4] == 1 && m[5] == 0 && m[6] == 0 && m[7] == 0 && m[8] == 1
}

// IsAffine 判断矩阵是否为纯仿射变换（无透视分量）
// 返回: bool 是否为仿射矩阵
func (m Matrix) IsAffine() bool {
	return m[6] == 0 && m[7] == 0 && m[8] == 1
}

// Finite 判断矩阵全部元素是否均为有限数
// 返回: bool 是否有限
func (m Matrix) Finite() bool {
	for _, v := range m {
		if v-v != 0 {
			return false
		}
	}
	return true
}

// Mul 返回矩阵乘积m*o（先应用o再应用m）
// 入参: o 右乘矩阵
// 返回: Matrix 复合变换矩阵
func (m Matrix) Mul(o Matrix) Matrix {
	if m.IsAffine() && o.IsAffine() {
		return Matrix{
			m[0]*o[0] + m[1]*o[3],
			m[0]*o[1] + m[1]*o[4],
			m[0]*o[2] + m[1]*o[5] + m[2],
			m[3]*o[0] + m[4]*o[3],
			m[3]*o[1] + m[4]*o[4],
			m[3]*o[2] + m[4]*o[5] + m[5],
			0, 0, 1,
		}
	}
	return Matrix{
		m[0]*o[0] + m[1]*o[3] + m[2]*o[6],
		m[0]*o[1] + m[1]*o[4] + m[2]*o[7],
		m[0]*o[2] + m[1]*o[5] + m[2]*o[8],
		m[3]*o[0] + m[4]*o[3] + m[5]*o[6],
		m[3]*o[1] + m[4]*o[4] + m[5]*o[7],
		m[3]*o[2] + m[4]*o[5] + m[5]*o[8],
		m[6]*o[0] + m[7]*o[3] + m[8]*o[6],
		m[6]*o[1] + m[7]*o[4] + m[8]*o[7],
		m[6]*o[2] + m[7]*o[5] + m[8]*o[8],
	}
}

// Determinant 返回矩阵行列式
// 返回: float64 行列式值
func (m Matrix) Determinant() float64 {
	if m.IsAffine() {
		return m[0]*m[4] - m[1]*m[3]
	}
	return m[0]*(m[4]*m[8]-m[5]*m[7]) - m[1]*(m[3]*m[8]-m[5]*m[6]) + m[2]*(m[3]*m[7]-m[4]*m[6])
}

// Invert 计算逆矩阵，奇异矩阵返回false
// 返回: Matrix 逆矩阵, bool 是否可逆
func (m Matrix) Invert() (Matrix, bool) {
	if !m.Finite() {
		return Matrix{}, false
	}
	if m.IsAffine() {
		det := m[0]*m[4] - m[1]*m[3]
		if math.Abs(det) <= 1e-18 || math.IsNaN(det) || math.IsInf(det, 0) {
			return Matrix{}, false
		}
		inv := 1 / det
		a := m[4] * inv
		b := -m[1] * inv
		d := -m[3] * inv
		e := m[0] * inv
		out := Matrix{a, b, -(a*m[2] + b*m[5]), d, e, -(d*m[2] + e*m[5]), 0, 0, 1}
		if !out.Finite() {
			return Matrix{}, false
		}
		return out, true
	}
	c00 := m[4]*m[8] - m[5]*m[7]
	c01 := -(m[3]*m[8] - m[5]*m[6])
	c02 := m[3]*m[7] - m[4]*m[6]
	det := m[0]*c00 + m[1]*c01 + m[2]*c02
	if math.Abs(det) <= 1e-18 || math.IsNaN(det) || math.IsInf(det, 0) {
		return Matrix{}, false
	}
	inv := 1 / det
	out := Matrix{
		c00 * inv, (m[2]*m[7] - m[1]*m[8]) * inv, (m[1]*m[5] - m[2]*m[4]) * inv,
		c01 * inv, (m[0]*m[8] - m[2]*m[6]) * inv, (m[2]*m[3] - m[0]*m[5]) * inv,
		c02 * inv, (m[1]*m[6] - m[0]*m[7]) * inv, (m[0]*m[4] - m[1]*m[3]) * inv,
	}
	if !out.Finite() {
		return Matrix{}, false
	}
	return out, true
}

// TransformPoint 对二维坐标点执行仿射或透视变换
// 入参: p 输入点
// 返回: Point 变换结果
func (m Matrix) TransformPoint(p Point) Point {
	x := m[0]*p.X + m[1]*p.Y + m[2]
	y := m[3]*p.X + m[4]*p.Y + m[5]
	if m.IsAffine() {
		return Point{X: x, Y: y}
	}
	w := m[6]*p.X + m[7]*p.Y + m[8]
	if math.Abs(w) <= 1e-18 {
		return Point{}
	}
	return Point{X: x / w, Y: y / w}
}

// TransformVector 对二维方向向量执行线性部分变换（忽略平移）
// 入参: v 输入向量
// 返回: Point 变换后的向量
func (m Matrix) TransformVector(v Point) Point {
	return Point{X: m[0]*v.X + m[1]*v.Y, Y: m[3]*v.X + m[4]*v.Y}
}

// MaxScale 返回矩阵线性列向量的最大欧氏长度，用于细分容差与线宽估算
// 返回: float64 最大缩放倍率
func (m Matrix) MaxScale() float64 {
	return max(math.Hypot(m[0], m[3]), math.Hypot(m[1], m[4]))
}

// AffineParams 按标准顺序返回[a b c d e f]六个仿射参数
// 返回: [6]float64 六元仿射参数
func (m Matrix) AffineParams() [6]float64 {
	return [6]float64{m[0], m[3], m[1], m[4], m[2], m[5]}
}
