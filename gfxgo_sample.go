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

import "math"

// FilterMode 定义图像纹理重采样插值模式
type FilterMode uint8

// 图像重采样模式枚举
const (
	FilterAuto FilterMode = iota
	FilterNearest
	FilterBilinear
	FilterBicubic
)

// sampleSurfacePremul 按指定重采样与延展模式在浮点图像坐标(u,v)处采样预乘颜色
// 入参: s 图像表面, u 源像素X坐标, v 源像素Y坐标, filter 重采样模式, spread 边缘延展模式, scaleX 水平降采步长, scaleY 垂直降采步长
// 返回: Color 预乘浮点颜色
func sampleSurfacePremul(s *Surface, u, v float64, filter FilterMode, spread SpreadMode, scaleX, scaleY float64) Color {
	if s == nil || s.Width <= 0 || s.Height <= 0 {
		return Transparent
	}
	if spread == SpreadNone && (u < 0 || v < 0 || u >= float64(s.Width) || v >= float64(s.Height)) {
		return Transparent
	}
	if filter == FilterAuto {
		if scaleX > 1.5 || scaleY > 1.5 {
			return sampleBoxAreaPremul(s, u, v, scaleX, scaleY, spread)
		}
		filter = FilterBilinear
	}
	switch filter {
	case FilterNearest:
		ix, iy, ok := mapSampleCoord(int(math.Floor(u)), int(math.Floor(v)), s.Width, s.Height, spread)
		if !ok {
			return Transparent
		}
		return s.PixelPremulAt(ix, iy)
	case FilterBicubic:
		return sampleBicubicPremul(s, u-0.5, v-0.5, spread)
	default:
		return sampleBilinearPremul(s, u-0.5, v-0.5, spread)
	}
}

// sampleBilinearPremul 执行双线性预乘颜色插值
// 入参: s 源表面, fx 像素中心X坐标, fy 像素中心Y坐标, spread 延展模式
// 返回: Color 预乘插值颜色
func sampleBilinearPremul(s *Surface, fx, fy float64, spread SpreadMode) Color {
	x0 := int(math.Floor(fx))
	y0 := int(math.Floor(fy))
	tx := float32(fx - float64(x0))
	ty := float32(fy - float64(y0))
	c00 := fetchPixelSpread(s, x0, y0, spread)
	c10 := fetchPixelSpread(s, x0+1, y0, spread)
	c01 := fetchPixelSpread(s, x0, y0+1, spread)
	c11 := fetchPixelSpread(s, x0+1, y0+1, spread)
	ux, uy := 1-tx, 1-ty
	w00, w10, w01, w11 := ux*uy, tx*uy, ux*ty, tx*ty
	return Color{
		R: c00.R*w00 + c10.R*w10 + c01.R*w01 + c11.R*w11,
		G: c00.G*w00 + c10.G*w10 + c01.G*w01 + c11.G*w11,
		B: c00.B*w00 + c10.B*w10 + c01.B*w01 + c11.B*w11,
		A: c00.A*w00 + c10.A*w10 + c01.A*w01 + c11.A*w11,
	}
}

// sampleBicubicPremul 执行Catmull-Rom双三次预乘插值
// 入参: s 源表面, fx 像素中心X坐标, fy 像素中心Y坐标, spread 延展模式
// 返回: Color 预乘插值颜色
func sampleBicubicPremul(s *Surface, fx, fy float64, spread SpreadMode) Color {
	x0 := int(math.Floor(fx))
	y0 := int(math.Floor(fy))
	tx := fx - float64(x0)
	ty := fy - float64(y0)
	var wx, wy [4]float32
	for i := range 4 {
		wx[i] = float32(catmullRom(float64(i-1) - tx))
		wy[i] = float32(catmullRom(float64(i-1) - ty))
	}
	var out Color
	for j := range 4 {
		var row Color
		for i := range 4 {
			p := fetchPixelSpread(s, x0+i-1, y0+j-1, spread)
			w := wx[i]
			row.R += p.R * w
			row.G += p.G * w
			row.B += p.B * w
			row.A += p.A * w
		}
		w := wy[j]
		out.R += row.R * w
		out.G += row.G * w
		out.B += row.B * w
		out.A += row.A * w
	}
	out.A = clampUnit32(out.A)
	out.R = min(max(out.R, 0), out.A)
	out.G = min(max(out.G, 0), out.A)
	out.B = min(max(out.B, 0), out.A)
	return out
}

// sampleBoxAreaPremul 对高倍率缩小图像执行盒式区域平均降采样，有效抑制锯齿与摩尔纹
// 入参: s 源表面, u 中心X, v 中心Y, scaleX 水平覆盖宽度, scaleY 垂直覆盖高度, spread 延展模式
// 返回: Color 预乘区域均值颜色
func sampleBoxAreaPremul(s *Surface, u, v, scaleX, scaleY float64, spread SpreadMode) Color {
	hx := min(max(scaleX*0.5, 0.5), 16)
	hy := min(max(scaleY*0.5, 0.5), 16)
	x0, x1 := int(math.Floor(u-hx)), int(math.Floor(u+hx))
	y0, y1 := int(math.Floor(v-hy)), int(math.Floor(v+hy))
	var sumR, sumG, sumB, sumA float32
	count := 0
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			p := fetchPixelSpread(s, x, y, spread)
			sumR += p.R
			sumG += p.G
			sumB += p.B
			sumA += p.A
			count++
		}
	}
	if count == 0 {
		return Transparent
	}
	inv := 1.0 / float32(count)
	return Color{R: sumR * inv, G: sumG * inv, B: sumB * inv, A: sumA * inv}
}

// fetchPixelSpread 按延展模式读取整数坐标处预乘像素
// 入参: s 源表面, x 整数X, y 整数Y, spread 延展模式
// 返回: Color 预乘像素
func fetchPixelSpread(s *Surface, x, y int, spread SpreadMode) Color {
	ix, iy, ok := mapSampleCoord(x, y, s.Width, s.Height, spread)
	if !ok {
		return Transparent
	}
	return s.PixelPremulAt(ix, iy)
}

// mapSampleCoord 按延展策略将整数坐标映射至合法像素索引
// 入参: x 横坐标, y 纵坐标, w 宽度, h 高度, spread 延展模式
// 返回: int 映射X, int 映射Y, bool 是否有效
func mapSampleCoord(x, y, w, h int, spread SpreadMode) (int, int, bool) {
	switch spread {
	case SpreadRepeat:
		x = ((x % w) + w) % w
		y = ((y % h) + h) % h
		return x, y, true
	case SpreadReflect:
		x = reflectIndex(x, w)
		y = reflectIndex(y, h)
		return x, y, true
	case SpreadNone:
		if x < 0 || y < 0 || x >= w || y >= h {
			return 0, 0, false
		}
		return x, y, true
	default:
		return min(max(x, 0), w-1), min(max(y, 0), h-1), true
	}
}

// reflectIndex 将越界像素索引镜像反射回[0,n-1]
// 入参: i 原始索引, n 长度
// 返回: int 合法索引
func reflectIndex(i, n int) int {
	if n <= 1 {
		return 0
	}
	period := 2 * n
	i = ((i % period) + period) % period
	if i >= n {
		return period - 1 - i
	}
	return i
}

// catmullRom 计算Catmull-Rom三次样条核权重
// 入参: x 偏移距离
// 返回: float64 权重值
func catmullRom(x float64) float64 {
	x = math.Abs(x)
	if x < 1 {
		return 1.5*x*x*x - 2.5*x*x + 1
	}
	if x < 2 {
		return -0.5*x*x*x + 2.5*x*x - 4*x + 2
	}
	return 0
}
