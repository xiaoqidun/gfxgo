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
	"encoding/binary"
	"image"
	"image/color"
	"math"
)

// PixelFormat 定义统一像素表面的通道排列与位深格式
type PixelFormat uint8

// 像素表面格式枚举
const (
	PixelRGBA8Premul PixelFormat = iota
	PixelBGRA8Premul
	PixelRGBA16Premul
	PixelRGBA32FPremul
	PixelAlpha8
	PixelGray8
	PixelGray16
)

// Surface 表示跨2D/3D与CPU/GPU共享的像素表面，支持多色深及image.Image零拷贝互操作
type Surface struct {
	ID       uint64
	Width    int
	Height   int
	Stride   int
	Channels int
	Format   PixelFormat
	Space    ColorSpace
	Data     []byte
}

// Channels 返回像素格式对应的颜色或掩码通道数
// 返回: int 通道数
func (f PixelFormat) Channels() int {
	switch f {
	case PixelAlpha8, PixelGray8, PixelGray16:
		return 1
	default:
		return 4
	}
}

// BytesPerPixel 返回像素格式对应的单像素字节数
// 返回: int 单像素字节数
func (f PixelFormat) BytesPerPixel() int {
	switch f {
	case PixelRGBA8Premul, PixelBGRA8Premul:
		return 4
	case PixelRGBA16Premul:
		return 8
	case PixelRGBA32FPremul:
		return 16
	case PixelAlpha8, PixelGray8:
		return 1
	case PixelGray16:
		return 2
	default:
		return 4
	}
}

// NewSurface 分配指定尺寸、格式与色彩空间的新像素表面
// 入参: w 宽度, h 高度, format 像素格式, space 色彩空间
// 返回: *Surface 像素表面, error 参数错误
func NewSurface(w, h int, format PixelFormat, space ColorSpace) (*Surface, error) {
	if w <= 0 || h <= 0 {
		return nil, ErrInvalid
	}
	bpp := format.BytesPerPixel()
	if int64(w) > int64(math.MaxInt)/int64(bpp) {
		return nil, ErrInvalid
	}
	stride := w * bpp
	if int64(h) > int64(math.MaxInt)/int64(stride) {
		return nil, ErrInvalid
	}
	total := stride * h
	return &Surface{
		ID:       allocResourceID(),
		Width:    w,
		Height:   h,
		Stride:   stride,
		Channels: format.Channels(),
		Format:   format,
		Space:    space,
		Data:     make([]byte, total),
	}, nil
}

// SurfaceFromRGBA 零拷贝包装标准库*image.RGBA为PixelRGBA8Premul表面
// 入参: img 目标RGBA图像, space 色彩空间
// 返回: *Surface 像素表面, error 参数错误
func SurfaceFromRGBA(img *image.RGBA, space ColorSpace) (*Surface, error) {
	if img == nil {
		return nil, ErrInvalid
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 || img.Stride < w*4 {
		return nil, ErrInvalid
	}
	offset := img.PixOffset(b.Min.X, b.Min.Y)
	if offset < 0 || offset > len(img.Pix) {
		return nil, ErrInvalid
	}
	need := int64(h-1)*int64(img.Stride) + int64(w)*4
	if int64(len(img.Pix)-offset) < need {
		return nil, ErrInvalid
	}
	return &Surface{
		ID:       allocResourceID(),
		Width:    w,
		Height:   h,
		Stride:   img.Stride,
		Channels: 4,
		Format:   PixelRGBA8Premul,
		Space:    space,
		Data:     img.Pix[offset:],
	}, nil
}

// SurfaceFromImage 将任意标准库image.Image转换为只读或可写Surface，*image.RGBA走零拷贝路径
// 入参: img 源图像, space 色彩空间
// 返回: *Surface 像素表面, error 转换错误
func SurfaceFromImage(img image.Image, space ColorSpace) (*Surface, error) {
	if img == nil {
		return nil, ErrInvalid
	}
	if rgba, ok := img.(*image.RGBA); ok {
		return SurfaceFromRGBA(rgba, space)
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return nil, ErrInvalid
	}
	switch src := img.(type) {
	case *image.NRGBA:
		s, err := NewSurface(w, h, PixelRGBA8Premul, space)
		if err != nil {
			return nil, err
		}
		for y := range h {
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			dOff := y * s.Stride
			for range w {
				sr, sg, sb, sa := src.Pix[sOff], src.Pix[sOff+1], src.Pix[sOff+2], src.Pix[sOff+3]
				if sa == 255 {
					s.Data[dOff], s.Data[dOff+1], s.Data[dOff+2], s.Data[dOff+3] = sr, sg, sb, 255
				} else if sa > 0 {
					a := uint32(sa)
					s.Data[dOff] = uint8(div255(uint32(sr) * a))
					s.Data[dOff+1] = uint8(div255(uint32(sg) * a))
					s.Data[dOff+2] = uint8(div255(uint32(sb) * a))
					s.Data[dOff+3] = sa
				}
				sOff += 4
				dOff += 4
			}
		}
		return s, nil
	case *image.Alpha:
		s, err := NewSurface(w, h, PixelAlpha8, space)
		if err != nil {
			return nil, err
		}
		for y := range h {
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			copy(s.Data[y*s.Stride:y*s.Stride+w], src.Pix[sOff:sOff+w])
		}
		return s, nil
	case *image.Gray:
		s, err := NewSurface(w, h, PixelRGBA8Premul, space)
		if err != nil {
			return nil, err
		}
		for y := range h {
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			dOff := y * s.Stride
			for x := range w {
				v := src.Pix[sOff+x]
				s.Data[dOff], s.Data[dOff+1], s.Data[dOff+2], s.Data[dOff+3] = v, v, v, 255
				dOff += 4
			}
		}
		return s, nil
	case *image.RGBA64:
		s, err := NewSurface(w, h, PixelRGBA16Premul, space)
		if err != nil {
			return nil, err
		}
		for y := range h {
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			dOff := y * s.Stride
			for range w {
				binary.LittleEndian.PutUint16(s.Data[dOff:], binary.BigEndian.Uint16(src.Pix[sOff:]))
				binary.LittleEndian.PutUint16(s.Data[dOff+2:], binary.BigEndian.Uint16(src.Pix[sOff+2:]))
				binary.LittleEndian.PutUint16(s.Data[dOff+4:], binary.BigEndian.Uint16(src.Pix[sOff+4:]))
				binary.LittleEndian.PutUint16(s.Data[dOff+6:], binary.BigEndian.Uint16(src.Pix[sOff+6:]))
				sOff += 8
				dOff += 8
			}
		}
		return s, nil
	case *image.NRGBA64:
		s, err := NewSurface(w, h, PixelRGBA16Premul, space)
		if err != nil {
			return nil, err
		}
		for y := range h {
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			dOff := y * s.Stride
			for range w {
				r := uint32(binary.BigEndian.Uint16(src.Pix[sOff:]))
				g := uint32(binary.BigEndian.Uint16(src.Pix[sOff+2:]))
				bl := uint32(binary.BigEndian.Uint16(src.Pix[sOff+4:]))
				a := uint32(binary.BigEndian.Uint16(src.Pix[sOff+6:]))
				if a == 65535 {
					binary.LittleEndian.PutUint16(s.Data[dOff:], uint16(r))
					binary.LittleEndian.PutUint16(s.Data[dOff+2:], uint16(g))
					binary.LittleEndian.PutUint16(s.Data[dOff+4:], uint16(bl))
					binary.LittleEndian.PutUint16(s.Data[dOff+6:], 65535)
				} else if a > 0 {
					binary.LittleEndian.PutUint16(s.Data[dOff:], uint16((r*a+32767)/65535))
					binary.LittleEndian.PutUint16(s.Data[dOff+2:], uint16((g*a+32767)/65535))
					binary.LittleEndian.PutUint16(s.Data[dOff+4:], uint16((bl*a+32767)/65535))
					binary.LittleEndian.PutUint16(s.Data[dOff+6:], uint16(a))
				}
				sOff += 8
				dOff += 8
			}
		}
		return s, nil
	}
	s, err := NewSurface(w, h, PixelRGBA8Premul, space)
	if err != nil {
		return nil, err
	}
	for y := range h {
		dOff := y * s.Stride
		for x := range w {
			r, g, bl, a := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			s.Data[dOff] = uint8(r >> 8)
			s.Data[dOff+1] = uint8(g >> 8)
			s.Data[dOff+2] = uint8(bl >> 8)
			s.Data[dOff+3] = uint8(a >> 8)
			dOff += 4
		}
	}
	return s, nil
}

// Clear 用指定非预乘颜色高速清空整个像素表面
// 入参: c 背景颜色
func (s *Surface) Clear(c Color) {
	if !s.valid() {
		return
	}
	if c.A <= 0 {
		rowBytes := s.Width * s.Format.BytesPerPixel()
		for y := range s.Height {
			row := s.Data[y*s.Stride : y*s.Stride+rowBytes]
			clear(row)
		}
		return
	}
	switch s.Format {
	case PixelRGBA8Premul, PixelBGRA8Premul:
		px := c.ToRGBA8()
		var v uint32
		if s.Format == PixelBGRA8Premul {
			v = uint32(px.B) | uint32(px.G)<<8 | uint32(px.R)<<16 | uint32(px.A)<<24
		} else {
			v = uint32(px.R) | uint32(px.G)<<8 | uint32(px.B)<<16 | uint32(px.A)<<24
		}
		rowBytes := s.Width * 4
		first := s.Data[:rowBytes]
		binary.LittleEndian.PutUint32(first[0:], v)
		for filled := 4; filled < rowBytes; filled <<= 1 {
			copy(first[filled:rowBytes], first[:filled])
		}
		for y := 1; y < s.Height; y++ {
			copy(s.Data[y*s.Stride:y*s.Stride+rowBytes], first)
		}
	case PixelRGBA16Premul:
		px := c.ToRGBA64()
		rowBytes := s.Width * 8
		first := s.Data[:rowBytes]
		binary.LittleEndian.PutUint16(first[0:], px.R)
		binary.LittleEndian.PutUint16(first[2:], px.G)
		binary.LittleEndian.PutUint16(first[4:], px.B)
		binary.LittleEndian.PutUint16(first[6:], px.A)
		for filled := 8; filled < rowBytes; filled <<= 1 {
			copy(first[filled:rowBytes], first[:filled])
		}
		for y := 1; y < s.Height; y++ {
			copy(s.Data[y*s.Stride:y*s.Stride+rowBytes], first)
		}
	case PixelRGBA32FPremul:
		pm := c.Premul()
		rowBytes := s.Width * 16
		first := s.Data[:rowBytes]
		binary.LittleEndian.PutUint32(first[0:], math.Float32bits(pm.R))
		binary.LittleEndian.PutUint32(first[4:], math.Float32bits(pm.G))
		binary.LittleEndian.PutUint32(first[8:], math.Float32bits(pm.B))
		binary.LittleEndian.PutUint32(first[12:], math.Float32bits(pm.A))
		for filled := 16; filled < rowBytes; filled <<= 1 {
			copy(first[filled:rowBytes], first[:filled])
		}
		for y := 1; y < s.Height; y++ {
			copy(s.Data[y*s.Stride:y*s.Stride+rowBytes], first)
		}
	case PixelAlpha8:
		a := clampByte(float64(c.A) * 255.0)
		first := s.Data[:s.Width]
		first[0] = a
		for filled := 1; filled < s.Width; filled <<= 1 {
			copy(first[filled:s.Width], first[:filled])
		}
		for y := 1; y < s.Height; y++ {
			copy(s.Data[y*s.Stride:y*s.Stride+s.Width], first)
		}
	case PixelGray8:
		pm := c.Premul()
		g := clampByte((0.2126*float64(pm.R) + 0.7152*float64(pm.G) + 0.0722*float64(pm.B)) * 255.0)
		first := s.Data[:s.Width]
		first[0] = g
		for filled := 1; filled < s.Width; filled <<= 1 {
			copy(first[filled:s.Width], first[:filled])
		}
		for y := 1; y < s.Height; y++ {
			copy(s.Data[y*s.Stride:y*s.Stride+s.Width], first)
		}
	case PixelGray16:
		pm := c.Premul()
		g := clampUint16((0.2126*float64(pm.R) + 0.7152*float64(pm.G) + 0.0722*float64(pm.B)) * 65535.0)
		rowBytes := s.Width * 2
		first := s.Data[:rowBytes]
		binary.LittleEndian.PutUint16(first[0:], g)
		for filled := 2; filled < rowBytes; filled <<= 1 {
			copy(first[filled:rowBytes], first[:filled])
		}
		for y := 1; y < s.Height; y++ {
			copy(s.Data[y*s.Stride:y*s.Stride+rowBytes], first)
		}
	}
}

// AsRGBA 在格式为PixelRGBA8Premul时零拷贝返回*image.RGBA视图，否则返回nil
// 返回: *image.RGBA 共享像素视图
func (s *Surface) AsRGBA() *image.RGBA {
	if !s.valid() || s.Format != PixelRGBA8Premul {
		return nil
	}
	return &image.RGBA{Pix: s.Data, Stride: s.Stride, Rect: image.Rect(0, 0, s.Width, s.Height)}
}

// ToImage 将表面转换为标准库image.Image，RGBA8表面优先零拷贝返回
// 返回: image.Image 标准图像对象
func (s *Surface) ToImage() image.Image {
	if !s.valid() {
		return nil
	}
	if rgba := s.AsRGBA(); rgba != nil {
		return rgba
	}
	if s.Format == PixelRGBA16Premul {
		out := image.NewRGBA64(image.Rect(0, 0, s.Width, s.Height))
		for y := range s.Height {
			sOff := y * s.Stride
			dOff := y * out.Stride
			for range s.Width {
				r := binary.LittleEndian.Uint16(s.Data[sOff:])
				g := binary.LittleEndian.Uint16(s.Data[sOff+2:])
				b := binary.LittleEndian.Uint16(s.Data[sOff+4:])
				a := binary.LittleEndian.Uint16(s.Data[sOff+6:])
				out.Pix[dOff], out.Pix[dOff+1] = uint8(r>>8), uint8(r)
				out.Pix[dOff+2], out.Pix[dOff+3] = uint8(g>>8), uint8(g)
				out.Pix[dOff+4], out.Pix[dOff+5] = uint8(b>>8), uint8(b)
				out.Pix[dOff+6], out.Pix[dOff+7] = uint8(a>>8), uint8(a)
				sOff += 8
				dOff += 8
			}
		}
		return out
	}
	if s.Format == PixelBGRA8Premul {
		out := image.NewRGBA(image.Rect(0, 0, s.Width, s.Height))
		for y := range s.Height {
			sRow := s.Data[y*s.Stride:]
			dRow := out.Pix[y*out.Stride:]
			for x := 0; x < s.Width*4; x += 4 {
				dRow[x], dRow[x+1], dRow[x+2], dRow[x+3] = sRow[x+2], sRow[x+1], sRow[x], sRow[x+3]
			}
		}
		return out
	}
	out := image.NewRGBA(image.Rect(0, 0, s.Width, s.Height))
	for y := range s.Height {
		dOff := y * out.Stride
		for x := range s.Width {
			px := s.PixelPremulAt(x, y)
			out.Pix[dOff] = clampByte(float64(px.R) * 255.0)
			out.Pix[dOff+1] = clampByte(float64(px.G) * 255.0)
			out.Pix[dOff+2] = clampByte(float64(px.B) * 255.0)
			out.Pix[dOff+3] = clampByte(float64(px.A) * 255.0)
			dOff += 4
		}
	}
	return out
}

// PixelPremulAt 读取指定坐标的预乘浮点像素值（越界返回全透明）
// 入参: x 横坐标, y 纵坐标
// 返回: Color 预乘浮点像素
func (s *Surface) PixelPremulAt(x, y int) Color {
	if s == nil || x < 0 || y < 0 || x >= s.Width || y >= s.Height {
		return Transparent
	}
	switch s.Format {
	case PixelRGBA8Premul:
		o := y*s.Stride + x*4
		return Color{R: float32(s.Data[o]) / 255.0, G: float32(s.Data[o+1]) / 255.0, B: float32(s.Data[o+2]) / 255.0, A: float32(s.Data[o+3]) / 255.0}
	case PixelBGRA8Premul:
		o := y*s.Stride + x*4
		return Color{R: float32(s.Data[o+2]) / 255.0, G: float32(s.Data[o+1]) / 255.0, B: float32(s.Data[o]) / 255.0, A: float32(s.Data[o+3]) / 255.0}
	case PixelRGBA16Premul:
		o := y*s.Stride + x*8
		return Color{
			R: float32(binary.LittleEndian.Uint16(s.Data[o:])) / 65535.0,
			G: float32(binary.LittleEndian.Uint16(s.Data[o+2:])) / 65535.0,
			B: float32(binary.LittleEndian.Uint16(s.Data[o+4:])) / 65535.0,
			A: float32(binary.LittleEndian.Uint16(s.Data[o+6:])) / 65535.0,
		}
	case PixelRGBA32FPremul:
		o := y*s.Stride + x*16
		return Color{
			R: math.Float32frombits(binary.LittleEndian.Uint32(s.Data[o:])),
			G: math.Float32frombits(binary.LittleEndian.Uint32(s.Data[o+4:])),
			B: math.Float32frombits(binary.LittleEndian.Uint32(s.Data[o+8:])),
			A: math.Float32frombits(binary.LittleEndian.Uint32(s.Data[o+12:])),
		}
	case PixelAlpha8:
		a := float32(s.Data[y*s.Stride+x]) / 255.0
		return Color{R: a, G: a, B: a, A: a}
	case PixelGray8:
		g := float32(s.Data[y*s.Stride+x]) / 255.0
		return Color{R: g, G: g, B: g, A: 1}
	case PixelGray16:
		o := y*s.Stride + x*2
		g := float32(binary.LittleEndian.Uint16(s.Data[o:])) / 65535.0
		return Color{R: g, G: g, B: g, A: 1}
	default:
		return Transparent
	}
}

// SetPixelPremul 写入指定坐标的预乘浮点像素值
// 入参: x 横坐标, y 纵坐标, c 预乘浮点像素
func (s *Surface) SetPixelPremul(x, y int, c Color) {
	if s == nil || x < 0 || y < 0 || x >= s.Width || y >= s.Height {
		return
	}
	switch s.Format {
	case PixelRGBA8Premul:
		o := y*s.Stride + x*4
		s.Data[o] = clampByte(float64(c.R) * 255.0)
		s.Data[o+1] = clampByte(float64(c.G) * 255.0)
		s.Data[o+2] = clampByte(float64(c.B) * 255.0)
		s.Data[o+3] = clampByte(float64(c.A) * 255.0)
	case PixelBGRA8Premul:
		o := y*s.Stride + x*4
		s.Data[o] = clampByte(float64(c.B) * 255.0)
		s.Data[o+1] = clampByte(float64(c.G) * 255.0)
		s.Data[o+2] = clampByte(float64(c.R) * 255.0)
		s.Data[o+3] = clampByte(float64(c.A) * 255.0)
	case PixelRGBA16Premul:
		o := y*s.Stride + x*8
		binary.LittleEndian.PutUint16(s.Data[o:], clampUint16(float64(c.R)*65535.0))
		binary.LittleEndian.PutUint16(s.Data[o+2:], clampUint16(float64(c.G)*65535.0))
		binary.LittleEndian.PutUint16(s.Data[o+4:], clampUint16(float64(c.B)*65535.0))
		binary.LittleEndian.PutUint16(s.Data[o+6:], clampUint16(float64(c.A)*65535.0))
	case PixelRGBA32FPremul:
		o := y*s.Stride + x*16
		binary.LittleEndian.PutUint32(s.Data[o:], math.Float32bits(c.R))
		binary.LittleEndian.PutUint32(s.Data[o+4:], math.Float32bits(c.G))
		binary.LittleEndian.PutUint32(s.Data[o+8:], math.Float32bits(c.B))
		binary.LittleEndian.PutUint32(s.Data[o+12:], math.Float32bits(c.A))
	case PixelAlpha8:
		s.Data[y*s.Stride+x] = clampByte(float64(c.A) * 255.0)
	case PixelGray8:
		s.Data[y*s.Stride+x] = clampByte((0.2126*float64(c.R) + 0.7152*float64(c.G) + 0.0722*float64(c.B)) * 255.0)
	case PixelGray16:
		o := y*s.Stride + x*2
		binary.LittleEndian.PutUint16(s.Data[o:], clampUint16((0.2126*float64(c.R)+0.7152*float64(c.G)+0.0722*float64(c.B))*65535.0))
	}
}

// RGBA8At 高速读取RGBA8表面的预乘八位像素
// 入参: x 横坐标, y 纵坐标
// 返回: color.RGBA 预乘八位像素
func (s *Surface) RGBA8At(x, y int) color.RGBA {
	if s == nil || x < 0 || y < 0 || x >= s.Width || y >= s.Height {
		return color.RGBA{}
	}
	if s.Format == PixelRGBA8Premul {
		o := y*s.Stride + x*4
		return color.RGBA{R: s.Data[o], G: s.Data[o+1], B: s.Data[o+2], A: s.Data[o+3]}
	}
	px := s.PixelPremulAt(x, y)
	return color.RGBA{
		R: clampByte(float64(px.R) * 255.0),
		G: clampByte(float64(px.G) * 255.0),
		B: clampByte(float64(px.B) * 255.0),
		A: clampByte(float64(px.A) * 255.0),
	}
}

// valid 检查像素表面尺寸、行跨度与底层字节缓冲长度是否一致
// 返回: bool 是否合法可用
func (s *Surface) valid() bool {
	if s == nil || s.Width <= 0 || s.Height <= 0 {
		return false
	}
	bpp := s.Format.BytesPerPixel()
	rowBytes := int64(s.Width) * int64(bpp)
	if int64(s.Stride) < rowBytes {
		return false
	}
	need := int64(s.Height-1)*int64(s.Stride) + rowBytes
	return int64(len(s.Data)) >= need
}
