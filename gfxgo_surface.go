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
	"context"
	"encoding/binary"
	"image"
	"image/color"
	"math"
	"sync"
	"sync/atomic"
)

// 像素表面格式枚举与表面缓冲池总字节及单块上限常量
const (
	PixelRGBA8Premul PixelFormat = iota
	PixelBGRA8Premul
	PixelRGBA16Premul
	PixelRGBA32FPremul
	PixelAlpha8
	PixelGray8
	PixelGray16
	surfacePoolMaxTotalBytes = 10 << 20
	surfacePoolMaxItemBytes  = 36 << 20
	surfacePoolSmallTiers    = 6
)

// surfacePoolSizes、surfacePoolTierCaps、ycbcr查找表、packed1BitLUT与globalSurfacePool保存分档容量、单桶上限、色域表、1-bit展开表与全局有界缓冲池
var (
	surfacePoolSizes = [16]int{
		64 << 10,
		128 << 10,
		256 << 10,
		512 << 10,
		1 << 20,
		2 << 20,
		3 << 20,
		4 << 20,
		6 << 20,
		8 << 20,
		12 << 20,
		16 << 20,
		24 << 20,
		36 << 20,
		48 << 20,
		64 << 20,
	}
	surfacePoolTierCaps = [16]int{
		8, 8, 4, 4,
		4, 4, 1, 1,
		1, 1, 1, 1,
		1, 1, 0, 0,
	}
	ycbcrCrToR        [256]int32
	ycbcrCbToG        [256]int32
	ycbcrCrToG        [256]int32
	ycbcrCbToB        [256]int32
	packed1BitLUT     [256][32]byte
	globalSurfacePool surfaceBufPool
)

// PixelFormat 定义统一像素表面的通道排列与位深格式
type PixelFormat uint8

// Surface 表示跨2D/3D与CPU/GPU共享的像素表面，支持多色深、不透明元数据及image.Image零拷贝互操作
type Surface struct {
	ID       uint64
	Width    int
	Height   int
	Stride   int
	Channels int
	Format   PixelFormat
	Space    ColorSpace
	Opaque   bool
	Data     []byte
	pooled   *pooledSurfaceBuf
}

// packed1BitImage 为支持1-bit打包位图零装箱直读的隐式Interface
type packed1BitImage interface {
	Packed1Bit() ([]byte, int, bool)
}

// pooledBuf 封装池化字节切片指针以消除装箱分配
type pooledBuf struct {
	buf []byte
}

// pooledSurfaceBuf 持有池化表面底层缓冲与幂等归还标记，支持Surface值拷贝而不产生并发ABA
type pooledSurfaceBuf struct {
	pb       *pooledBuf
	tier     int
	released atomic.Bool
}

// surfacePoolBucket 保存单个尺寸档位的互斥有界空闲切片栈
type surfacePoolBucket struct {
	mu      sync.Mutex
	entries []*pooledBuf
}

// surfaceBufPool 对2MiB及以下常规条带与小缓冲维持10MiB以内强引用热池（满载溢流sync.Pool），大于2MiB的整页大画布交由sync.Pool供GC自动回收
type surfaceBufPool struct {
	buckets    [surfacePoolSmallTiers]surfacePoolBucket
	overflow   [surfacePoolSmallTiers]sync.Pool
	large      [16 - surfacePoolSmallTiers]sync.Pool
	totalBytes atomic.Int64
}

// init 预计算YCbCr到RGB精确整数查找表与1-bit位展开RGBA8查找表
func init() {
	for i := range 256 {
		c := int32(i) - 128
		ycbcrCrToR[i] = 91881 * c
		ycbcrCbToG[i] = -22554 * c
		ycbcrCrToG[i] = -46802 * c
		ycbcrCbToB[i] = 116130 * c
		for k := range 8 {
			o := k * 4
			if (i>>(7-uint(k)))&1 != 0 {
				packed1BitLUT[i][o] = 255
				packed1BitLUT[i][o+1] = 255
				packed1BitLUT[i][o+2] = 255
			}
			packed1BitLUT[i][o+3] = 255
		}
	}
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
	stride, total, err := surfaceByteLayout(w, h, format)
	if err != nil {
		return nil, err
	}
	return &Surface{
		ID:       allocResourceID(),
		Width:    w,
		Height:   h,
		Stride:   stride,
		Channels: format.Channels(),
		Format:   format,
		Space:    space,
		Opaque:   format == PixelGray8 || format == PixelGray16,
		Data:     make([]byte, total),
	}, nil
}

// AcquireSurface 从受总字节预算管控的分档池获取清零后的像素表面，使用完毕后可调用Release归还
// 入参: w 宽度, h 高度, format 像素格式, space 色彩空间
// 返回: *Surface 像素表面, error 参数错误
func AcquireSurface(w, h int, format PixelFormat, space ColorSpace) (*Surface, error) {
	s, err := acquireSurfaceRaw(w, h, format, space)
	if err != nil {
		return nil, err
	}
	clear(s.Data)
	return s, nil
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
		Opaque:   false,
		Data:     img.Pix[offset:],
	}, nil
}

// SurfaceFromImage 将任意标准库image.Image转换为只读或可写Surface，*image.RGBA走零拷贝路径
// 入参: img 源图像, space 色彩空间
// 返回: *Surface 像素表面, error 转换错误
func SurfaceFromImage(img image.Image, space ColorSpace) (*Surface, error) {
	return surfaceFromImageInternal(context.Background(), img, space, false)
}

// SurfaceFromImageContext 将任意标准库image.Image高速转换为Surface并响应Context取消
// 入参: ctx 取消Context, img 源图像, space 色彩空间
// 返回: *Surface 像素表面, error 转换或取消错误
func SurfaceFromImageContext(ctx context.Context, img image.Image, space ColorSpace) (*Surface, error) {
	return surfaceFromImageInternal(ctx, img, space, false)
}

// SurfaceFromImagePooledContext 将标准库image.Image高速转换为池化Surface并在完毕后支持Release归还，*image.RGBA仍走零拷贝路径（不占池，Release为空操作）
// 入参: ctx 取消Context, img 源图像, space 色彩空间
// 返回: *Surface 像素表面, error 转换或取消错误
func SurfaceFromImagePooledContext(ctx context.Context, img image.Image, space ColorSpace) (*Surface, error) {
	return surfaceFromImageInternal(ctx, img, space, true)
}

// AlphaMaskFromImageContext 将标准库图像提取为PixelAlpha8覆盖掩码并支持反相与Context取消
// *image.Alpha取Alpha通道，*image.Gray与*image.Gray16取灰度，其余彩色图像按BT.601亮度提取并忽略Alpha通道
// 入参: ctx 取消Context, img 源图像, invert 是否对通道值执行255反相
// 返回: *Surface Alpha8掩码表面, error 转换或取消错误
func AlphaMaskFromImageContext(ctx context.Context, img image.Image, invert bool) (*Surface, error) {
	if img == nil {
		return nil, ErrInvalid
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return nil, ErrInvalid
	}
	dst, err := NewSurface(w, h, PixelAlpha8, SRGB())
	if err != nil {
		return nil, err
	}
	xor := uint8(0)
	if invert {
		xor = 255
	}
	switch s := img.(type) {
	case *image.Alpha:
		if err := copyGrayBytesToAlphaMask(ctx, s.Pix, s.PixOffset(b.Min.X, b.Min.Y), s.Stride, dst, w, h, invert); err != nil {
			return nil, err
		}
	case *image.Gray:
		if err := copyGrayBytesToAlphaMask(ctx, s.Pix, s.PixOffset(b.Min.X, b.Min.Y), s.Stride, dst, w, h, invert); err != nil {
			return nil, err
		}
	case *image.Gray16:
		if !validImagePixBuffer(s.Pix, s.PixOffset(b.Min.X, b.Min.Y), s.Stride, w*2, h) {
			return nil, ErrInvalid
		}
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			sRow := s.Pix[s.PixOffset(b.Min.X, b.Min.Y+y):]
			dRow := dst.Data[y*dst.Stride:]
			for x := range w {
				dRow[x] = sRow[x*2] ^ xor
			}
		}
	case *image.NRGBA:
		if err := copyRGBA8LumaToAlphaMask(ctx, s.Pix, s.PixOffset(b.Min.X, b.Min.Y), s.Stride, dst, w, h, xor); err != nil {
			return nil, err
		}
	case *image.RGBA:
		if err := copyRGBA8LumaToAlphaMask(ctx, s.Pix, s.PixOffset(b.Min.X, b.Min.Y), s.Stride, dst, w, h, xor); err != nil {
			return nil, err
		}
	case *image.Paletted:
		if !validImagePixBuffer(s.Pix, s.PixOffset(b.Min.X, b.Min.Y), s.Stride, w, h) {
			return nil, ErrInvalid
		}
		var pal [256]uint8
		for i, c := range s.Palette {
			if i >= 256 {
				break
			}
			r, g, bl, _ := c.RGBA()
			luma := uint8((19595*r + 38470*g + 7471*bl + 1<<23) >> 24)
			pal[i] = luma ^ xor
		}
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			sRow := s.Pix[s.PixOffset(b.Min.X, b.Min.Y+y):]
			dRow := dst.Data[y*dst.Stride:]
			for x := range w {
				dRow[x] = pal[sRow[x]]
			}
		}
	case interface{ NRGBA64At(int, int) color.NRGBA64 }:
		for y := range h {
			if y&15 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			sy := b.Min.Y + y
			dRow := dst.Data[y*dst.Stride:]
			for x := range w {
				c := s.NRGBA64At(b.Min.X+x, sy)
				luma := uint8((19595*uint32(c.R) + 38470*uint32(c.G) + 7471*uint32(c.B) + 1<<23) >> 24)
				dRow[x] = luma ^ xor
			}
		}
	default:
		for y := range h {
			if y&15 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			sy := b.Min.Y + y
			dRow := dst.Data[y*dst.Stride:]
			for x := range w {
				r, g, bl, _ := img.At(b.Min.X+x, sy).RGBA()
				luma := uint8((19595*r + 38470*g + 7471*bl + 1<<23) >> 24)
				dRow[x] = luma ^ xor
			}
		}
	}
	return dst, nil
}

// Release 幂等归还由池借用的像素表面底层缓冲，普通Surface调用为空操作
func (s *Surface) Release() {
	if s == nil || s.pooled == nil {
		return
	}
	h := s.pooled
	s.pooled = nil
	s.Data = nil
	s.Width = 0
	s.Height = 0
	s.Stride = 0
	s.Opaque = false
	globalSurfacePool.put(h)
}

// Clear 用指定非预乘颜色高速清空整个像素表面并同步更新Opaque元数据
// 入参: c 背景颜色
func (s *Surface) Clear(c Color) {
	if !s.valid() {
		return
	}
	bpp := s.Format.BytesPerPixel()
	rowBytes := s.Width * bpp
	if c.A <= 0 {
		s.Opaque = s.Format == PixelGray8 || s.Format == PixelGray16
		if s.Stride == rowBytes {
			clear(s.Data[:rowBytes*s.Height])
			return
		}
		for y := range s.Height {
			clear(s.Data[y*s.Stride : y*s.Stride+rowBytes])
		}
		return
	}
	switch s.Format {
	case PixelRGBA8Premul, PixelBGRA8Premul:
		px := c.ToRGBA8()
		s.Opaque = px.A == 255
		var v uint32
		if s.Format == PixelBGRA8Premul {
			v = uint32(px.B) | uint32(px.G)<<8 | uint32(px.R)<<16 | uint32(px.A)<<24
		} else {
			v = uint32(px.R) | uint32(px.G)<<8 | uint32(px.B)<<16 | uint32(px.A)<<24
		}
		binary.LittleEndian.PutUint32(s.Data[0:], v)
	case PixelRGBA16Premul:
		px := c.ToRGBA64()
		s.Opaque = px.A == 65535
		binary.LittleEndian.PutUint16(s.Data[0:], px.R)
		binary.LittleEndian.PutUint16(s.Data[2:], px.G)
		binary.LittleEndian.PutUint16(s.Data[4:], px.B)
		binary.LittleEndian.PutUint16(s.Data[6:], px.A)
	case PixelRGBA32FPremul:
		pm := c.Premul()
		s.Opaque = pm.A >= 1
		binary.LittleEndian.PutUint32(s.Data[0:], math.Float32bits(pm.R))
		binary.LittleEndian.PutUint32(s.Data[4:], math.Float32bits(pm.G))
		binary.LittleEndian.PutUint32(s.Data[8:], math.Float32bits(pm.B))
		binary.LittleEndian.PutUint32(s.Data[12:], math.Float32bits(pm.A))
	case PixelAlpha8:
		a := clampByte(float64(c.A) * 255.0)
		s.Opaque = a == 255
		s.Data[0] = a
	case PixelGray8:
		s.Opaque = true
		pm := c.Premul()
		s.Data[0] = clampByte((0.2126*float64(pm.R) + 0.7152*float64(pm.G) + 0.0722*float64(pm.B)) * 255.0)
	case PixelGray16:
		s.Opaque = true
		pm := c.Premul()
		binary.LittleEndian.PutUint16(s.Data[0:], clampUint16((0.2126*float64(pm.R)+0.7152*float64(pm.G)+0.0722*float64(pm.B))*65535.0))
	default:
		return
	}
	fillRepeatedBytes(s.Data, s.Stride, rowBytes, s.Height, bpp)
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
	if !s.setPixelPremulRaw(x, y, c) {
		s.Opaque = false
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

// surfacePoolTier 返回满足所需字节数的最小细化分档编号与档位容量，超出池范围返回-1
// 入参: size 所需字节数
// 返回: int 分档索引, int 档位容量
func surfacePoolTier(size int) (int, int) {
	if size < surfacePoolSizes[0] || size > surfacePoolSizes[len(surfacePoolSizes)-1] {
		return -1, size
	}
	for i, capSize := range surfacePoolSizes {
		if size <= capSize {
			return i, capSize
		}
	}
	return -1, size
}

// get 从轻量小块热池或可GC大块sync.Pool借出满足所需字节数的底层缓冲切片与幂等归还句柄
// 入参: size 所需字节数
// 返回: []byte 像素切片, *pooledSurfaceBuf 池归还句柄
func (p *surfaceBufPool) get(size int) ([]byte, *pooledSurfaceBuf) {
	tier, allocCap := surfacePoolTier(size)
	if tier < 0 || surfacePoolTierCaps[tier] == 0 {
		return make([]byte, size), nil
	}
	var pb *pooledBuf
	if tier < surfacePoolSmallTiers {
		b := &p.buckets[tier]
		b.mu.Lock()
		if n := len(b.entries); n > 0 {
			pb = b.entries[n-1]
			b.entries[n-1] = nil
			b.entries = b.entries[:n-1]
		}
		b.mu.Unlock()
		if pb != nil {
			p.totalBytes.Add(-int64(allocCap))
		} else if v := p.overflow[tier].Get(); v != nil {
			pb = v.(*pooledBuf)
		}
	} else if v := p.large[tier-surfacePoolSmallTiers].Get(); v != nil {
		pb = v.(*pooledBuf)
	}
	if pb == nil {
		pb = &pooledBuf{buf: make([]byte, allocCap)}
	}
	return pb.buf[:size], &pooledSurfaceBuf{pb: pb, tier: tier}
}

// put 幂等归还分档缓冲切片，2MiB及以下受10MiB总预算强热池与sync.Pool溢流管理，大于2MiB大画布交由sync.Pool供GC回收
// 入参: h 池归还句柄
func (p *surfaceBufPool) put(h *pooledSurfaceBuf) {
	if h == nil || !h.released.CompareAndSwap(false, true) {
		return
	}
	pb := h.pb
	tier := h.tier
	h.pb = nil
	if pb == nil || len(pb.buf) == 0 || tier < 0 || tier >= len(surfacePoolTierCaps) {
		return
	}
	maxCount := surfacePoolTierCaps[tier]
	allocCap := int64(cap(pb.buf))
	if maxCount == 0 || allocCap > surfacePoolMaxItemBytes {
		return
	}
	if tier >= surfacePoolSmallTiers {
		p.large[tier-surfacePoolSmallTiers].Put(pb)
		return
	}
	for {
		cur := p.totalBytes.Load()
		if cur+allocCap > surfacePoolMaxTotalBytes {
			p.overflow[tier].Put(pb)
			return
		}
		if p.totalBytes.CompareAndSwap(cur, cur+allocCap) {
			break
		}
	}
	b := &p.buckets[tier]
	b.mu.Lock()
	if len(b.entries) < maxCount {
		b.entries = append(b.entries, pb)
		b.mu.Unlock()
		return
	}
	b.mu.Unlock()
	p.totalBytes.Add(-allocCap)
	p.overflow[tier].Put(pb)
}

// validImagePixBuffer 校验标准库平面图像底层切片与行跨度足以安全覆盖矩形区域
// 入参: pix 像素字节切片, offset 起点偏移, stride 行字节跨度, rowBytes 有效行字节数, height 行数
// 返回: bool 底层切片布局是否合法
func validImagePixBuffer(pix []byte, offset, stride, rowBytes, height int) bool {
	if offset < 0 || stride < rowBytes || height <= 0 || rowBytes <= 0 || offset >= len(pix) {
		return false
	}
	need := int64(height-1)*int64(stride) + int64(rowBytes)
	return int64(len(pix)-offset) >= need
}

// validYCbCrImage 校验标准库*image.YCbCr的亮度与色度平面底层切片足以覆盖边界矩形
// 入参: src YCbCr源图像, b 有效边界矩形
// 返回: bool 平面布局是否合法
func validYCbCrImage(src *image.YCbCr, b image.Rectangle) bool {
	w, h := b.Dx(), b.Dy()
	if !validImagePixBuffer(src.Y, src.YOffset(b.Min.X, b.Min.Y), src.YStride, w, h) {
		return false
	}
	c0 := src.COffset(b.Min.X, b.Min.Y)
	cLast := src.COffset(b.Max.X-1, b.Max.Y-1)
	return c0 >= 0 && cLast >= c0 && cLast < len(src.Cb) && cLast < len(src.Cr)
}

// surfaceByteLayout 校验表面尺寸并计算行步幅与总字节数
// 入参: w 宽度, h 高度, format 像素格式
// 返回: int 行步幅, int 总字节数, error 参数错误
func surfaceByteLayout(w, h int, format PixelFormat) (int, int, error) {
	if w <= 0 || h <= 0 {
		return 0, 0, ErrInvalid
	}
	bpp := format.BytesPerPixel()
	if int64(w) > int64(math.MaxInt)/int64(bpp) {
		return 0, 0, ErrInvalid
	}
	stride := w * bpp
	if int64(h) > int64(math.MaxInt)/int64(stride) {
		return 0, 0, ErrInvalid
	}
	return stride, stride * h, nil
}

// acquireSurfaceRaw 从分档池获取未清零像素表面供全覆盖写入路径使用
// 入参: w 宽度, h 高度, format 像素格式, space 色彩空间
// 返回: *Surface 像素表面, error 参数错误
func acquireSurfaceRaw(w, h int, format PixelFormat, space ColorSpace) (*Surface, error) {
	stride, total, err := surfaceByteLayout(w, h, format)
	if err != nil {
		return nil, err
	}
	data, handle := globalSurfacePool.get(total)
	return &Surface{
		ID:       allocResourceID(),
		Width:    w,
		Height:   h,
		Stride:   stride,
		Channels: format.Channels(),
		Format:   format,
		Space:    space,
		Opaque:   format == PixelGray8 || format == PixelGray16,
		Data:     data,
		pooled:   handle,
	}, nil
}

// surfaceFromImageInternal 执行各标准图像格式到Surface的高速精确转换与不透明性追踪
// 入参: ctx 取消Context, img 源图像, space 色彩空间, pooled 是否从分档池分配缓冲
// 返回: *Surface 像素表面, error 转换或取消错误
func surfaceFromImageInternal(ctx context.Context, img image.Image, space ColorSpace, pooled bool) (*Surface, error) {
	if img == nil {
		return nil, ErrInvalid
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if rgba, ok := img.(*image.RGBA); ok {
		return SurfaceFromRGBA(rgba, space)
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return nil, ErrInvalid
	}
	alloc := func(format PixelFormat) (*Surface, error) {
		if pooled {
			return acquireSurfaceRaw(w, h, format, space)
		}
		return NewSurface(w, h, format, space)
	}
	switch src := img.(type) {
	case *image.NRGBA:
		rowBytes := w * 4
		if !validImagePixBuffer(src.Pix, src.PixOffset(b.Min.X, b.Min.Y), src.Stride, rowBytes, h) {
			return nil, ErrInvalid
		}
		s, err := alloc(PixelRGBA8Premul)
		if err != nil {
			return nil, err
		}
		const alphaMask64 = uint64(0xFF000000FF000000)
		allOpaque := true
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					s.Release()
					return nil, err
				}
			}
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			sRow := src.Pix[sOff : sOff+rowBytes]
			dRow := s.Data[y*s.Stride : y*s.Stride+rowBytes]
			rowOpaque := true
			i := 0
			for ; i+32 <= rowBytes; i += 32 {
				a := binary.LittleEndian.Uint64(sRow[i:]) &
					binary.LittleEndian.Uint64(sRow[i+8:]) &
					binary.LittleEndian.Uint64(sRow[i+16:]) &
					binary.LittleEndian.Uint64(sRow[i+24:])
				if a&alphaMask64 != alphaMask64 {
					rowOpaque = false
					break
				}
			}
			if rowOpaque {
				for ; i+8 <= rowBytes; i += 8 {
					if binary.LittleEndian.Uint64(sRow[i:])&alphaMask64 != alphaMask64 {
						rowOpaque = false
						break
					}
				}
			}
			if rowOpaque {
				for ; i < rowBytes; i += 4 {
					if sRow[i+3] != 255 {
						rowOpaque = false
						break
					}
				}
			}
			if rowOpaque {
				copy(dRow, sRow)
				continue
			}
			allOpaque = false
			if i > 0 {
				copy(dRow[:i], sRow[:i])
			}
			for ; i < rowBytes; i += 4 {
				sa := sRow[i+3]
				if sa == 255 {
					dRow[i], dRow[i+1], dRow[i+2], dRow[i+3] = sRow[i], sRow[i+1], sRow[i+2], 255
				} else if sa == 0 {
					binary.LittleEndian.PutUint32(dRow[i:], 0)
				} else {
					a := uint32(sa)
					dRow[i] = uint8(div255(uint32(sRow[i]) * a))
					dRow[i+1] = uint8(div255(uint32(sRow[i+1]) * a))
					dRow[i+2] = uint8(div255(uint32(sRow[i+2]) * a))
					dRow[i+3] = sa
				}
			}
		}
		s.Opaque = allOpaque
		return s, nil
	case *image.Alpha:
		if !validImagePixBuffer(src.Pix, src.PixOffset(b.Min.X, b.Min.Y), src.Stride, w, h) {
			return nil, ErrInvalid
		}
		s, err := alloc(PixelAlpha8)
		if err != nil {
			return nil, err
		}
		allOpaque := true
		for y := range h {
			if y&63 == 0 {
				if err := ctx.Err(); err != nil {
					s.Release()
					return nil, err
				}
			}
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			sRow := src.Pix[sOff : sOff+w]
			copy(s.Data[y*s.Stride:y*s.Stride+w], sRow)
			if allOpaque {
				for _, v := range sRow {
					if v != 255 {
						allOpaque = false
						break
					}
				}
			}
		}
		s.Opaque = allOpaque
		return s, nil
	case *image.Gray:
		if !validImagePixBuffer(src.Pix, src.PixOffset(b.Min.X, b.Min.Y), src.Stride, w, h) {
			return nil, ErrInvalid
		}
		s, err := alloc(PixelRGBA8Premul)
		if err != nil {
			return nil, err
		}
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					s.Release()
					return nil, err
				}
			}
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			sRow := src.Pix[sOff : sOff+w]
			dRow := s.Data[y*s.Stride : y*s.Stride+w*4]
			x, do := 0, 0
			for ; x+4 <= w; x += 4 {
				v0, v1, v2, v3 := uint32(sRow[x]), uint32(sRow[x+1]), uint32(sRow[x+2]), uint32(sRow[x+3])
				p0 := v0*0x010101 | 0xFF000000
				p1 := v1*0x010101 | 0xFF000000
				p2 := v2*0x010101 | 0xFF000000
				p3 := v3*0x010101 | 0xFF000000
				binary.LittleEndian.PutUint64(dRow[do:], uint64(p0)|uint64(p1)<<32)
				binary.LittleEndian.PutUint64(dRow[do+8:], uint64(p2)|uint64(p3)<<32)
				do += 16
			}
			for ; x < w; x++ {
				v := uint32(sRow[x])
				binary.LittleEndian.PutUint32(dRow[do:], v*0x010101|0xFF000000)
				do += 4
			}
		}
		s.Opaque = true
		return s, nil
	case *image.Gray16:
		if !validImagePixBuffer(src.Pix, src.PixOffset(b.Min.X, b.Min.Y), src.Stride, w*2, h) {
			return nil, ErrInvalid
		}
		s, err := alloc(PixelRGBA16Premul)
		if err != nil {
			return nil, err
		}
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					s.Release()
					return nil, err
				}
			}
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			dOff := y * s.Stride
			for range w {
				v := binary.BigEndian.Uint16(src.Pix[sOff:])
				binary.LittleEndian.PutUint16(s.Data[dOff:], v)
				binary.LittleEndian.PutUint16(s.Data[dOff+2:], v)
				binary.LittleEndian.PutUint16(s.Data[dOff+4:], v)
				binary.LittleEndian.PutUint16(s.Data[dOff+6:], 65535)
				sOff += 2
				dOff += 8
			}
		}
		s.Opaque = true
		return s, nil
	case *image.YCbCr:
		if !validYCbCrImage(src, b) {
			return nil, ErrInvalid
		}
		s, err := alloc(PixelRGBA8Premul)
		if err != nil {
			return nil, err
		}
		if err := convertYCbCrToSurface(ctx, src, b, s); err != nil {
			s.Release()
			return nil, err
		}
		s.Opaque = true
		return s, nil
	case *image.CMYK:
		if !validImagePixBuffer(src.Pix, src.PixOffset(b.Min.X, b.Min.Y), src.Stride, w*4, h) {
			return nil, ErrInvalid
		}
		s, err := alloc(PixelRGBA8Premul)
		if err != nil {
			return nil, err
		}
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					s.Release()
					return nil, err
				}
			}
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			dOff := y * s.Stride
			for range w {
				r, g, bl := color.CMYKToRGB(src.Pix[sOff], src.Pix[sOff+1], src.Pix[sOff+2], src.Pix[sOff+3])
				s.Data[dOff], s.Data[dOff+1], s.Data[dOff+2], s.Data[dOff+3] = r, g, bl, 255
				sOff += 4
				dOff += 4
			}
		}
		s.Opaque = true
		return s, nil
	case *image.Paletted:
		if !validImagePixBuffer(src.Pix, src.PixOffset(b.Min.X, b.Min.Y), src.Stride, w, h) {
			return nil, ErrInvalid
		}
		s, err := alloc(PixelRGBA8Premul)
		if err != nil {
			return nil, err
		}
		var pal [256]uint32
		palOpaque := len(src.Palette) >= 256
		for i, c := range src.Palette {
			if i >= 256 {
				break
			}
			r, g, bl, a := c.RGBA()
			a8 := uint8(a >> 8)
			if a8 != 255 {
				palOpaque = false
			}
			pal[i] = uint32(uint8(r>>8)) | uint32(uint8(g>>8))<<8 | uint32(uint8(bl>>8))<<16 | uint32(a8)<<24
		}
		allOpaque := true
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					s.Release()
					return nil, err
				}
			}
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			sRow := src.Pix[sOff : sOff+w]
			dRow := s.Data[y*s.Stride : y*s.Stride+w*4]
			if palOpaque {
				for x, idx := range sRow {
					binary.LittleEndian.PutUint32(dRow[x*4:], pal[idx])
				}
			} else {
				for x, idx := range sRow {
					p := pal[idx]
					if p>>24 != 255 {
						allOpaque = false
					}
					binary.LittleEndian.PutUint32(dRow[x*4:], p)
				}
			}
		}
		s.Opaque = allOpaque
		return s, nil
	case *image.RGBA64:
		if !validImagePixBuffer(src.Pix, src.PixOffset(b.Min.X, b.Min.Y), src.Stride, w*8, h) {
			return nil, ErrInvalid
		}
		s, err := alloc(PixelRGBA16Premul)
		if err != nil {
			return nil, err
		}
		allOpaque := true
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					s.Release()
					return nil, err
				}
			}
			sOff := src.PixOffset(b.Min.X, b.Min.Y+y)
			dOff := y * s.Stride
			for range w {
				a := binary.BigEndian.Uint16(src.Pix[sOff+6:])
				if a != 65535 {
					allOpaque = false
				}
				binary.LittleEndian.PutUint16(s.Data[dOff:], binary.BigEndian.Uint16(src.Pix[sOff:]))
				binary.LittleEndian.PutUint16(s.Data[dOff+2:], binary.BigEndian.Uint16(src.Pix[sOff+2:]))
				binary.LittleEndian.PutUint16(s.Data[dOff+4:], binary.BigEndian.Uint16(src.Pix[sOff+4:]))
				binary.LittleEndian.PutUint16(s.Data[dOff+6:], a)
				sOff += 8
				dOff += 8
			}
		}
		s.Opaque = allOpaque
		return s, nil
	case *image.NRGBA64:
		if !validImagePixBuffer(src.Pix, src.PixOffset(b.Min.X, b.Min.Y), src.Stride, w*8, h) {
			return nil, ErrInvalid
		}
		s, err := alloc(PixelRGBA16Premul)
		if err != nil {
			return nil, err
		}
		allOpaque := true
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					s.Release()
					return nil, err
				}
			}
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
					allOpaque = false
					binary.LittleEndian.PutUint16(s.Data[dOff:], uint16((r*a+32767)/65535))
					binary.LittleEndian.PutUint16(s.Data[dOff+2:], uint16((g*a+32767)/65535))
					binary.LittleEndian.PutUint16(s.Data[dOff+4:], uint16((bl*a+32767)/65535))
					binary.LittleEndian.PutUint16(s.Data[dOff+6:], uint16(a))
				} else {
					allOpaque = false
					binary.LittleEndian.PutUint64(s.Data[dOff:], 0)
				}
				sOff += 8
				dOff += 8
			}
		}
		s.Opaque = allOpaque
		return s, nil
	case packed1BitImage:
		rowBytes := (w-1)/8 + 1
		pix, stride, inverted := src.Packed1Bit()
		if pix != nil && stride >= rowBytes && h <= len(pix)/stride {
			s, err := alloc(PixelRGBA8Premul)
			if err != nil {
				return nil, err
			}
			var xorMask byte
			if inverted {
				xorMask = 0xFF
			}
			fullBytes := w >> 3
			remBytes := (w & 7) * 4
			for y := range h {
				if y&31 == 0 {
					if err := ctx.Err(); err != nil {
						s.Release()
						return nil, err
					}
				}
				sRow := pix[y*stride : y*stride+rowBytes]
				dRow := s.Data[y*s.Stride : y*s.Stride+w*4]
				if fullBytes > 0 {
					_ = sRow[fullBytes-1]
					_ = dRow[fullBytes*32-1]
					for bx := range fullBytes {
						copy(dRow[bx*32:bx*32+32], packed1BitLUT[sRow[bx]^xorMask][:])
					}
				}
				if remBytes > 0 {
					copy(dRow[fullBytes*32:fullBytes*32+remBytes], packed1BitLUT[sRow[fullBytes]^xorMask][:remBytes])
				}
			}
			s.Opaque = true
			return s, nil
		}
	case interface{ NRGBA64At(int, int) color.NRGBA64 }:
		s, err := alloc(PixelRGBA8Premul)
		if err != nil {
			return nil, err
		}
		allOpaque := true
		for y := range h {
			if y&15 == 0 {
				if err := ctx.Err(); err != nil {
					s.Release()
					return nil, err
				}
			}
			sy := b.Min.Y + y
			dOff := y * s.Stride
			for x := range w {
				c := src.NRGBA64At(b.Min.X+x, sy)
				sa := uint8(c.A >> 8)
				if sa == 255 {
					s.Data[dOff], s.Data[dOff+1], s.Data[dOff+2], s.Data[dOff+3] = uint8(c.R>>8), uint8(c.G>>8), uint8(c.B>>8), 255
				} else if sa > 0 {
					allOpaque = false
					a := uint32(sa)
					s.Data[dOff] = uint8(div255(uint32(c.R>>8) * a))
					s.Data[dOff+1] = uint8(div255(uint32(c.G>>8) * a))
					s.Data[dOff+2] = uint8(div255(uint32(c.B>>8) * a))
					s.Data[dOff+3] = sa
				} else {
					allOpaque = false
					binary.LittleEndian.PutUint32(s.Data[dOff:], 0)
				}
				dOff += 4
			}
		}
		s.Opaque = allOpaque
		return s, nil
	}
	s, err := alloc(PixelRGBA8Premul)
	if err != nil {
		return nil, err
	}
	allOpaque := true
	for y := range h {
		if y&15 == 0 {
			if err := ctx.Err(); err != nil {
				s.Release()
				return nil, err
			}
		}
		dOff := y * s.Stride
		for x := range w {
			r, g, bl, a := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			a8 := uint8(a >> 8)
			if a8 != 255 {
				allOpaque = false
			}
			s.Data[dOff] = uint8(r >> 8)
			s.Data[dOff+1] = uint8(g >> 8)
			s.Data[dOff+2] = uint8(bl >> 8)
			s.Data[dOff+3] = a8
			dOff += 4
		}
	}
	s.Opaque = allOpaque
	return s, nil
}

// ycbcrPixelPack 按与标准库color.YCbCrToRGB逐bit等价的定点查表将单像素打包为小端RGBA8
// 入参: yv 亮度, crR 红色色度分量, cbcrG 绿色色度分量, cbB 蓝色色度分量
// 返回: uint32 小端打包不透明RGBA8像素
func ycbcrPixelPack(yv uint8, crR, cbcrG, cbB int32) uint32 {
	yy1 := int32(yv) * 0x10101
	r := yy1 + crR
	if uint32(r)&0xff000000 == 0 {
		r >>= 16
	} else {
		r = ^(r >> 31)
	}
	g := yy1 + cbcrG
	if uint32(g)&0xff000000 == 0 {
		g >>= 16
	} else {
		g = ^(g >> 31)
	}
	b := yy1 + cbB
	if uint32(b)&0xff000000 == 0 {
		b >>= 16
	} else {
		b = ^(b >> 31)
	}
	return uint32(uint8(r)) | uint32(uint8(g))<<8 | uint32(uint8(b))<<16 | 0xFF000000
}

// convertYCbCrRow42x 按2对色度4像素展开将单行4:2:0或4:2:2像素高速转入RGBA8行并消除边界检查
// 入参: yRow 亮度行, cbRow 蓝差色度行, crRow 红差色度行, dRow 目标RGBA8行, w 宽度, oddStart 起始X是否为奇数
func convertYCbCrRow42x(yRow, cbRow, crRow, dRow []byte, w int, oddStart bool) {
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	_ = yRow[w-1]
	_ = dRow[w*4-1]
	x, ci, do := 0, 0, 0
	if oddStart {
		cb, cr := cbRow[0], crRow[0]
		binary.LittleEndian.PutUint32(dRow[0:], ycbcrPixelPack(yRow[0], crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		x, ci, do = 1, 1, 4
	}
	pairs := (w - x) >> 1
	if pairs > 0 {
		cbSub := cbRow[ci : ci+pairs]
		crSub := crRow[ci : ci+pairs]
		_ = cbSub[pairs-1]
		_ = crSub[pairs-1]
		pi := 0
		for ; pi+2 <= pairs; pi += 2 {
			cb0, cr0 := cbSub[pi], crSub[pi]
			crR0, cbcrG0, cbB0 := crRTab[cr0], cbGTab[cb0]+crGTab[cr0], cbBTab[cb0]
			p0 := ycbcrPixelPack(yRow[x], crR0, cbcrG0, cbB0)
			p1 := ycbcrPixelPack(yRow[x+1], crR0, cbcrG0, cbB0)
			cb1, cr1 := cbSub[pi+1], crSub[pi+1]
			crR1, cbcrG1, cbB1 := crRTab[cr1], cbGTab[cb1]+crGTab[cr1], cbBTab[cb1]
			p2 := ycbcrPixelPack(yRow[x+2], crR1, cbcrG1, cbB1)
			p3 := ycbcrPixelPack(yRow[x+3], crR1, cbcrG1, cbB1)
			binary.LittleEndian.PutUint64(dRow[do:], uint64(p0)|uint64(p1)<<32)
			binary.LittleEndian.PutUint64(dRow[do+8:], uint64(p2)|uint64(p3)<<32)
			x += 4
			do += 16
		}
		for ; pi < pairs; pi++ {
			cb, cr := cbSub[pi], crSub[pi]
			crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
			p0 := ycbcrPixelPack(yRow[x], crR, cbcrG, cbB)
			p1 := ycbcrPixelPack(yRow[x+1], crR, cbcrG, cbB)
			binary.LittleEndian.PutUint64(dRow[do:], uint64(p0)|uint64(p1)<<32)
			x += 2
			do += 8
		}
		ci += pairs
	}
	if x < w {
		cb, cr := cbRow[ci], crRow[ci]
		binary.LittleEndian.PutUint32(dRow[do:], ycbcrPixelPack(yRow[x], crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
	}
}

// convertYCbCrDualRow420 融合4:2:0相邻两行共享同一行色度查表，每次2x2四像素批量直出RGBA8
// 入参: yRow0 偶行亮度, yRow1 奇行亮度, cbRow 共享Cb行, crRow 共享Cr行, dRow0 偶行RGBA8目标, dRow1 奇行RGBA8目标, w 宽度, oddStart 起始X是否为奇数
func convertYCbCrDualRow420(yRow0, yRow1, cbRow, crRow, dRow0, dRow1 []byte, w int, oddStart bool) {
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	_ = yRow0[w-1]
	_ = yRow1[w-1]
	_ = dRow0[w*4-1]
	_ = dRow1[w*4-1]
	x, ci, do := 0, 0, 0
	if oddStart {
		cb, cr := cbRow[0], crRow[0]
		crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
		binary.LittleEndian.PutUint32(dRow0[0:], ycbcrPixelPack(yRow0[0], crR, cbcrG, cbB))
		binary.LittleEndian.PutUint32(dRow1[0:], ycbcrPixelPack(yRow1[0], crR, cbcrG, cbB))
		x, ci, do = 1, 1, 4
	}
	pairs := (w - x) >> 1
	if pairs > 0 {
		cbSub := cbRow[ci : ci+pairs]
		crSub := crRow[ci : ci+pairs]
		_ = cbSub[pairs-1]
		_ = crSub[pairs-1]
		for pi := range pairs {
			cb, cr := cbSub[pi], crSub[pi]
			crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
			p00 := ycbcrPixelPack(yRow0[x], crR, cbcrG, cbB)
			p01 := ycbcrPixelPack(yRow0[x+1], crR, cbcrG, cbB)
			p10 := ycbcrPixelPack(yRow1[x], crR, cbcrG, cbB)
			p11 := ycbcrPixelPack(yRow1[x+1], crR, cbcrG, cbB)
			binary.LittleEndian.PutUint64(dRow0[do:], uint64(p00)|uint64(p01)<<32)
			binary.LittleEndian.PutUint64(dRow1[do:], uint64(p10)|uint64(p11)<<32)
			x += 2
			do += 8
		}
		ci += pairs
	}
	if x < w {
		cb, cr := cbRow[ci], crRow[ci]
		crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
		binary.LittleEndian.PutUint32(dRow0[do:], ycbcrPixelPack(yRow0[x], crR, cbcrG, cbB))
		binary.LittleEndian.PutUint32(dRow1[do:], ycbcrPixelPack(yRow1[x], crR, cbcrG, cbB))
	}
}

// convertYCbCrToSurface 外提子采样比并通过4x256查找表、4:2:0双行色度共享与4像素展开将*image.YCbCr高速精确转入Surface
// 入参: ctx 取消Context, src 源YCbCr图像, b 源边界矩形, dst 目标RGBA8表面
// 返回: error 取消错误
func convertYCbCrToSurface(ctx context.Context, src *image.YCbCr, b image.Rectangle, dst *Surface) error {
	w, h := b.Dx(), b.Dy()
	ratio := src.SubsampleRatio
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	if b.Min.X >= 0 && b.Min.Y >= 0 && ratio == image.YCbCrSubsampleRatio420 {
		oddStart := b.Min.X&1 == 1
		y := 0
		if b.Min.Y&1 == 1 {
			sy := b.Min.Y
			yBase := src.YOffset(b.Min.X, sy)
			cBase := src.COffset(b.Min.X, sy)
			convertYCbCrRow42x(src.Y[yBase:yBase+w], src.Cb[cBase:], src.Cr[cBase:], dst.Data[:w*4], w, oddStart)
			y = 1
		}
		for ; y+1 < h; y += 2 {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			sy := b.Min.Y + y
			yBase0 := src.YOffset(b.Min.X, sy)
			yBase1 := yBase0 + src.YStride
			cBase := src.COffset(b.Min.X, sy)
			dOff0 := y * dst.Stride
			dOff1 := dOff0 + dst.Stride
			convertYCbCrDualRow420(
				src.Y[yBase0:yBase0+w], src.Y[yBase1:yBase1+w],
				src.Cb[cBase:], src.Cr[cBase:],
				dst.Data[dOff0:dOff0+w*4], dst.Data[dOff1:dOff1+w*4],
				w, oddStart,
			)
		}
		if y < h {
			sy := b.Min.Y + y
			yBase := src.YOffset(b.Min.X, sy)
			cBase := src.COffset(b.Min.X, sy)
			dOff := y * dst.Stride
			convertYCbCrRow42x(src.Y[yBase:yBase+w], src.Cb[cBase:], src.Cr[cBase:], dst.Data[dOff:dOff+w*4], w, oddStart)
		}
		return nil
	}
	if b.Min.X >= 0 && (ratio == image.YCbCrSubsampleRatio420 || ratio == image.YCbCrSubsampleRatio422) {
		oddStart := b.Min.X&1 == 1
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			sy := b.Min.Y + y
			yBase := src.YOffset(b.Min.X, sy)
			cBase := src.COffset(b.Min.X, sy)
			dOff := y * dst.Stride
			convertYCbCrRow42x(src.Y[yBase:yBase+w], src.Cb[cBase:], src.Cr[cBase:], dst.Data[dOff:dOff+w*4], w, oddStart)
		}
		return nil
	}
	if ratio == image.YCbCrSubsampleRatio444 || ratio == image.YCbCrSubsampleRatio440 {
		for y := range h {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			sy := b.Min.Y + y
			yBase := src.YOffset(b.Min.X, sy)
			yRow := src.Y[yBase : yBase+w]
			cBase := src.COffset(b.Min.X, sy)
			cbRow := src.Cb[cBase : cBase+w]
			crRow := src.Cr[cBase : cBase+w]
			dRow := dst.Data[y*dst.Stride : y*dst.Stride+w*4]
			_ = yRow[w-1]
			_ = cbRow[w-1]
			_ = crRow[w-1]
			_ = dRow[w*4-1]
			x, do := 0, 0
			for ; x+4 <= w; x += 4 {
				cb0, cr0 := cbRow[x], crRow[x]
				cb1, cr1 := cbRow[x+1], crRow[x+1]
				cb2, cr2 := cbRow[x+2], crRow[x+2]
				cb3, cr3 := cbRow[x+3], crRow[x+3]
				p0 := ycbcrPixelPack(yRow[x], crRTab[cr0], cbGTab[cb0]+crGTab[cr0], cbBTab[cb0])
				p1 := ycbcrPixelPack(yRow[x+1], crRTab[cr1], cbGTab[cb1]+crGTab[cr1], cbBTab[cb1])
				p2 := ycbcrPixelPack(yRow[x+2], crRTab[cr2], cbGTab[cb2]+crGTab[cr2], cbBTab[cb2])
				p3 := ycbcrPixelPack(yRow[x+3], crRTab[cr3], cbGTab[cb3]+crGTab[cr3], cbBTab[cb3])
				binary.LittleEndian.PutUint64(dRow[do:], uint64(p0)|uint64(p1)<<32)
				binary.LittleEndian.PutUint64(dRow[do+8:], uint64(p2)|uint64(p3)<<32)
				do += 16
			}
			for ; x < w; x++ {
				cb, cr := cbRow[x], crRow[x]
				binary.LittleEndian.PutUint32(dRow[do:], ycbcrPixelPack(yRow[x], crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
				do += 4
			}
		}
		return nil
	}
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		sy := b.Min.Y + y
		yRow := src.Y[src.YOffset(b.Min.X, sy):]
		dRow := dst.Data[y*dst.Stride : y*dst.Stride+w*4]
		for x := range w {
			ci := src.COffset(b.Min.X+x, sy)
			cb, cr := src.Cb[ci], src.Cr[ci]
			binary.LittleEndian.PutUint32(dRow[x*4:], ycbcrPixelPack(yRow[x], crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		}
	}
	return nil
}

// copyGrayBytesToAlphaMask 将单字节灰度或Alpha平面复制或反相写入PixelAlpha8表面
// 入参: ctx 取消Context, pix 源字节切片, startOff 起始偏移, stride 源行跨度, dst 目标表面, w 宽度, h 高度, invert 是否255反相
// 返回: error 取消或参数错误
func copyGrayBytesToAlphaMask(ctx context.Context, pix []byte, startOff, stride int, dst *Surface, w, h int, invert bool) error {
	if !validImagePixBuffer(pix, startOff, stride, w, h) {
		return ErrInvalid
	}
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		sRow := pix[startOff+y*stride:]
		dRow := dst.Data[y*dst.Stride:]
		if !invert {
			copy(dRow[:w], sRow[:w])
			continue
		}
		for x := range w {
			dRow[x] = sRow[x] ^ 255
		}
	}
	return nil
}

// copyRGBA8LumaToAlphaMask 按BT.601亮度将RGBA或NRGBA平面提取并可选反相写入PixelAlpha8表面
// 入参: ctx 取消Context, pix 源字节切片, startOff 起始偏移, stride 源行跨度, dst 目标表面, w 宽度, h 高度, xor 掩码异或值(0或255)
// 返回: error 取消或参数错误
func copyRGBA8LumaToAlphaMask(ctx context.Context, pix []byte, startOff, stride int, dst *Surface, w, h int, xor uint8) error {
	if !validImagePixBuffer(pix, startOff, stride, w*4, h) {
		return ErrInvalid
	}
	for y := range h {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		sRow := pix[startOff+y*stride:]
		dRow := dst.Data[y*dst.Stride:]
		for x := range w {
			off := x * 4
			luma := uint8((19595*uint32(sRow[off]) + 38470*uint32(sRow[off+1]) + 7471*uint32(sRow[off+2]) + 32768) >> 16)
			dRow[x] = luma ^ xor
		}
	}
	return nil
}

// fillRepeatedBytes 将已写入首像素的前elemBytes字节按倍增复制高速铺满整个表面
// 入参: data 目标像素字节切片, stride 行跨度, rowBytes 有效行字节数, height 行数, elemBytes 单像素字节数
func fillRepeatedBytes(data []byte, stride, rowBytes, height, elemBytes int) {
	if stride == rowBytes {
		total := rowBytes * height
		dst := data[:total]
		for filled := elemBytes; filled < total; filled <<= 1 {
			copy(dst[filled:total], dst[:filled])
		}
		return
	}
	first := data[:rowBytes]
	for filled := elemBytes; filled < rowBytes; filled <<= 1 {
		copy(first[filled:rowBytes], first[:filled])
	}
	for y := 1; y < height; y++ {
		copy(data[y*stride:y*stride+rowBytes], first)
	}
}

// setPixelPremulRaw 仅写入指定坐标的预乘浮点像素而不修改Opaque元数据，供多线程瓦片渲染并发调用
// 入参: x 横坐标, y 纵坐标, c 预乘浮点像素
// 返回: bool 写入像素是否全不透明
func (s *Surface) setPixelPremulRaw(x, y int, c Color) bool {
	switch s.Format {
	case PixelRGBA8Premul:
		o := y*s.Stride + x*4
		a := clampByte(float64(c.A) * 255.0)
		s.Data[o] = clampByte(float64(c.R) * 255.0)
		s.Data[o+1] = clampByte(float64(c.G) * 255.0)
		s.Data[o+2] = clampByte(float64(c.B) * 255.0)
		s.Data[o+3] = a
		return a == 255
	case PixelBGRA8Premul:
		o := y*s.Stride + x*4
		a := clampByte(float64(c.A) * 255.0)
		s.Data[o] = clampByte(float64(c.B) * 255.0)
		s.Data[o+1] = clampByte(float64(c.G) * 255.0)
		s.Data[o+2] = clampByte(float64(c.R) * 255.0)
		s.Data[o+3] = a
		return a == 255
	case PixelRGBA16Premul:
		o := y*s.Stride + x*8
		a := clampUint16(float64(c.A) * 65535.0)
		binary.LittleEndian.PutUint16(s.Data[o:], clampUint16(float64(c.R)*65535.0))
		binary.LittleEndian.PutUint16(s.Data[o+2:], clampUint16(float64(c.G)*65535.0))
		binary.LittleEndian.PutUint16(s.Data[o+4:], clampUint16(float64(c.B)*65535.0))
		binary.LittleEndian.PutUint16(s.Data[o+6:], a)
		return a == 65535
	case PixelRGBA32FPremul:
		o := y*s.Stride + x*16
		binary.LittleEndian.PutUint32(s.Data[o:], math.Float32bits(c.R))
		binary.LittleEndian.PutUint32(s.Data[o+4:], math.Float32bits(c.G))
		binary.LittleEndian.PutUint32(s.Data[o+8:], math.Float32bits(c.B))
		binary.LittleEndian.PutUint32(s.Data[o+12:], math.Float32bits(c.A))
		return c.A >= 1
	case PixelAlpha8:
		a := clampByte(float64(c.A) * 255.0)
		s.Data[y*s.Stride+x] = a
		return a == 255
	case PixelGray8:
		s.Data[y*s.Stride+x] = clampByte((0.2126*float64(c.R) + 0.7152*float64(c.G) + 0.0722*float64(c.B)) * 255.0)
		return true
	case PixelGray16:
		o := y*s.Stride + x*2
		binary.LittleEndian.PutUint16(s.Data[o:], clampUint16((0.2126*float64(c.R)+0.7152*float64(c.G)+0.0722*float64(c.B))*65535.0))
		return true
	}
	return true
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
