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
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"image"
	"io"
	"math"
	"sync"
)

// RFC 2083 PNG色彩类型、行解码池、ICC上限与传递曲线类型常量
const (
	pngDecColorGray      = 0
	pngDecColorRGB       = 2
	pngDecColorIndexed   = 3
	pngDecColorGrayAlpha = 4
	pngDecColorRGBA      = 6
	pngDecRowBufMaxCap   = 512 << 10
	pngMaxICCPBytes      = 4 << 20
	pngCurveIdentity     = 0
	pngCurveSRGB         = 1
	pngCurveGamma        = 2
	pngCurvePara1        = 3
	pngCurvePara2        = 4
	pngCurvePara3        = 5
	pngCurvePara4        = 6
	pngCurveLUT          = 7
)

// PNG签名魔数、解码错误、行解码复用池与Adam7交错参数表
var (
	pngDecSignature  = [8]byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}
	errPNGCorrupt    = errors.New("invalid png data")
	pngAdam7StartX   = [7]int{0, 4, 0, 2, 0, 1, 0}
	pngAdam7StartY   = [7]int{0, 0, 4, 0, 2, 0, 1}
	pngAdam7StepX    = [7]int{8, 8, 4, 4, 2, 2, 1}
	pngAdam7StepY    = [7]int{8, 8, 8, 4, 4, 2, 2}
	pngDecRowBufPool sync.Pool
)

// NRGBAImage 保存非预乘8-bit NRGBA像素缓冲与不透明元数据，池化分配后须调用Release归还底层缓冲
type NRGBAImage struct {
	Width   int
	Height  int
	Stride  int
	Opaque  bool
	Data    []byte
	pooled  *pooledBuf
	poolGen uint64
}

// pngDecRowBuf 封装池化PNG行逆滤波双行工作切片，供sync.Pool零逃逸复用
type pngDecRowBuf struct {
	buf []byte
}

// pngDecChunkSpan 记录单个IDAT块载荷在输入切片中的起止区间
type pngDecChunkSpan struct {
	start int
	end   int
}

// pngIDATReader 对分布在多个IDAT块中的原始zlib字节流提供零拷贝顺序读取
type pngIDATReader struct {
	data  []byte
	spans []pngDecChunkSpan
	idx   int
	off   int
}

// pngDecHeader 保存IHDR、PLTE、tRNS、色彩配置块与IDAT切片元数据
type pngDecHeader struct {
	width      int
	height     int
	bitDepth   byte
	colorType  byte
	interlace  byte
	hasPLTE    bool
	palLen     int
	palRGB     [256][3]byte
	hasTRNS    bool
	trnsGray   uint16
	trnsR      uint16
	trnsG      uint16
	trnsB      uint16
	trnsAlpha  [256]byte
	trnsAlphaN int
	hasSRGB    bool
	srgbIntent byte
	hasGAMA    bool
	gammaRaw   uint32
	hasCHRM    bool
	chrm       [8]uint32
	hasICCP    bool
	iccpZlib   []byte
	idatSpans  []pngDecChunkSpan
	idatInline [8]pngDecChunkSpan
	idatBytes  uint64
}

// pngToneCurve 描述单通道线性化与逆线性化传递曲线
type pngToneCurve struct {
	kind  uint8
	gamma float64
	a     float64
	b     float64
	c     float64
	d     float64
	e     float64
	f     float64
	lut   []uint16
}

// pngColorTransform 实现PNG iCCP/cHRM/gAMA矩阵传递色彩空间与线性sRGB的双向转换
type pngColorTransform struct {
	isGray bool
	trc    [3]pngToneCurve
	toSRGB [3][3]float64
	fmSRGB [3][3]float64
}

// DecodePNGToNRGBA 高速解码RFC 2083 PNG字节流为非预乘*image.NRGBA（无损保留透明通道）
// 入参: data PNG原始字节切片
// 返回: *image.NRGBA 非预乘图像, error 解码错误
func DecodePNGToNRGBA(data []byte) (*image.NRGBA, error) {
	return DecodePNGToNRGBAContext(context.Background(), data)
}

// DecodePNGToNRGBAContext 高速解码RFC 2083 PNG字节流为非预乘*image.NRGBA并响应Context取消
// 入参: ctx 取消Context, data PNG原始字节切片
// 返回: *image.NRGBA 非预乘图像, error 解码或取消错误
func DecodePNGToNRGBAContext(ctx context.Context, data []byte) (*image.NRGBA, error) {
	img, err := decodePNGToNRGBAInternal(ctx, data, false)
	if err != nil {
		return nil, err
	}
	return img.AsNRGBA(), nil
}

// DecodePNGToNRGBAPooled 高速解码RFC 2083 PNG字节流并直出可归还池化的非预乘NRGBAImage
// 入参: data PNG原始字节切片
// 返回: *NRGBAImage 池化非预乘图像, error 解码错误
func DecodePNGToNRGBAPooled(data []byte) (*NRGBAImage, error) {
	return DecodePNGToNRGBAPooledContext(context.Background(), data)
}

// DecodePNGToNRGBAPooledContext 高速解码RFC 2083 PNG字节流并直出可归还池化的非预乘NRGBAImage，使用完毕须调用Release归还
// 入参: ctx 取消Context, data PNG原始字节切片
// 返回: *NRGBAImage 池化非预乘图像, error 解码或取消错误
func DecodePNGToNRGBAPooledContext(ctx context.Context, data []byte) (*NRGBAImage, error) {
	return decodePNGToNRGBAInternal(ctx, data, true)
}

// acquirePNGDecRowBuf 从对象池借用至少n字节的行逆滤波工作缓冲
// 入参: n 所需字节数
// 返回: *pngDecRowBuf 池化工作缓冲指针
func acquirePNGDecRowBuf(n int) *pngDecRowBuf {
	if v := pngDecRowBufPool.Get(); v != nil {
		rb := v.(*pngDecRowBuf)
		if cap(rb.buf) >= n {
			rb.buf = rb.buf[:n]
			return rb
		}
	}
	return &pngDecRowBuf{buf: make([]byte, n)}
}

// releasePNGDecRowBuf 将常规容量的行逆滤波工作缓冲归还对象池
// 入参: rb 待归还缓冲指针
func releasePNGDecRowBuf(rb *pngDecRowBuf) {
	if rb == nil || cap(rb.buf) == 0 || cap(rb.buf) > pngDecRowBufMaxCap {
		return
	}
	pngDecRowBufPool.Put(rb)
}

// DecodePNGToSurface 高速解码RFC 2083 PNG字节流并直出对应像素格式Surface
// 入参: data PNG原始字节切片
// 返回: *Surface 解码像素表面, error 解码错误
func DecodePNGToSurface(data []byte) (*Surface, error) {
	return DecodePNGToSurfaceContext(context.Background(), data)
}

// DecodePNGToSurfaceContext 高速解码RFC 2083 PNG字节流直出Surface并响应Context取消
// 入参: ctx 取消Context, data PNG原始字节切片
// 返回: *Surface 解码像素表面, error 解码或取消错误
func DecodePNGToSurfaceContext(ctx context.Context, data []byte) (*Surface, error) {
	return decodePNGToSurfaceInternal(ctx, data, false)
}

// DecodePNGToSurfacePooled 高速解码RFC 2083 PNG字节流并直出可归还池化Surface
// 入参: data PNG原始字节切片
// 返回: *Surface 池化像素表面, error 解码错误
func DecodePNGToSurfacePooled(data []byte) (*Surface, error) {
	return DecodePNGToSurfacePooledContext(context.Background(), data)
}

// DecodePNGToSurfacePooledContext 高速解码RFC 2083 PNG字节流直出池化Surface并响应Context取消，使用完毕可调用Release归还
// 入参: ctx 取消Context, data PNG原始字节切片
// 返回: *Surface 池化像素表面, error 解码或取消错误
func DecodePNGToSurfacePooledContext(ctx context.Context, data []byte) (*Surface, error) {
	return decodePNGToSurfaceInternal(ctx, data, true)
}

// decodePNGToSurfaceInternal 执行PNG块解析、自研zlib流解压、SIMD逆滤波并直写普通或池化Surface
// 入参: ctx 取消Context, data PNG原始字节切片, pooled 是否使用分档缓冲池分配
// 返回: *Surface 解码像素表面, error 解码或取消错误
func decodePNGToSurfaceInternal(ctx context.Context, data []byte, pooled bool) (*Surface, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var hdr pngDecHeader
	if err := parsePNGChunks(data, &hdr); err != nil {
		return nil, err
	}
	if !pngValidateDecodedBounds(&hdr) {
		return nil, errPNGCorrupt
	}
	space := resolvePNGColorSpace(&hdr)
	format := PixelRGBA8Premul
	directGray8 := hdr.colorType == pngDecColorGray && hdr.bitDepth == 8 && !hdr.hasTRNS && hdr.interlace == 0
	directGray1 := hdr.colorType == pngDecColorGray && hdr.bitDepth == 1 && !hdr.hasTRNS && hdr.interlace == 0
	directGray16 := hdr.colorType == pngDecColorGray && hdr.bitDepth == 16 && !hdr.hasTRNS
	isRGBA16 := hdr.bitDepth == 16 && !directGray16
	if directGray8 {
		format = PixelGray8
	} else if directGray1 {
		format = PixelGray1
	} else if directGray16 {
		format = PixelGray16
	} else if isRGBA16 {
		format = PixelRGBA16Premul
	}
	var surf *Surface
	var err error
	if pooled {
		surf, err = acquireSurfaceRaw(hdr.width, hdr.height, format, space)
	} else {
		surf, err = NewSurface(hdr.width, hdr.height, format, space)
	}
	if err != nil {
		return nil, err
	}
	var palPremul [256]uint32
	palOpaque := true
	if hdr.colorType == pngDecColorIndexed {
		for i := range hdr.palLen {
			a := byte(255)
			if hdr.hasTRNS && i < hdr.trnsAlphaN {
				a = hdr.trnsAlpha[i]
			}
			r, g, b := hdr.palRGB[i][0], hdr.palRGB[i][1], hdr.palRGB[i][2]
			if a < 255 {
				palOpaque = false
				if a == 0 {
					r, g, b = 0, 0, 0
				} else {
					r = uint8(div255(uint32(r) * uint32(a)))
					g = uint8(div255(uint32(g) * uint32(a)))
					b = uint8(div255(uint32(b) * uint32(a)))
				}
			}
			palPremul[i] = uint32(r) | uint32(g)<<8 | uint32(b)<<16 | uint32(a)<<24
		}
	}
	ir := pngIDATReader{data: data, spans: hdr.idatSpans}
	zr, err := AcquireZlibReader(&ir)
	if err != nil {
		surf.Release()
		return nil, err
	}
	defer ReleaseZlibReader(zr)
	bpp := pngBytesPerPixel(hdr.colorType, hdr.bitDepth)
	opaque := true
	if hdr.interlace == 0 {
		rowBytes := pngScanlineBytes(hdr.width, hdr.colorType, hdr.bitDepth)
		rb := acquirePNGDecRowBuf((rowBytes + 1) * 2)
		defer releasePNGDecRowBuf(rb)
		buf := rb.buf
		curBuf := buf[:rowBytes+1]
		prevBuf := buf[rowBytes+1:]
		for y := range hdr.height {
			if y&31 == 0 {
				if cerr := ctx.Err(); cerr != nil {
					surf.Release()
					return nil, cerr
				}
			}
			if _, rerr := io.ReadFull(zr, curBuf); rerr != nil {
				surf.Release()
				return nil, errPNGCorrupt
			}
			ft := curBuf[0]
			if ft > 4 {
				surf.Release()
				return nil, errPNGCorrupt
			}
			curRow := curBuf[1:]
			if y == 0 {
				UnfilterPNGRow(ft, curRow, nil, bpp)
			} else {
				UnfilterPNGRow(ft, curRow, prevBuf[1:], bpp)
			}
			dstRow := surf.Data[y*surf.Stride:]
			if directGray8 || directGray1 {
				copy(dstRow[:rowBytes], curRow)
			} else if directGray16 {
				decodePNGScanlineToGray16(dstRow, curRow, hdr.width, 0, 1)
			} else if isRGBA16 {
				if !decodePNGScanlineToRGBA16(dstRow, curRow, hdr.width, 0, 1, &hdr) {
					opaque = false
				}
			} else {
				rowOpaque, derr := decodePNGScanlineToRGBA8(dstRow, curRow, hdr.width, 0, 1, &hdr, &palPremul, palOpaque)
				if derr != nil {
					surf.Release()
					return nil, derr
				}
				if !rowOpaque {
					opaque = false
				}
			}
			curBuf, prevBuf = prevBuf, curBuf
		}
	} else {
		maxRowBytes := pngScanlineBytes(hdr.width, hdr.colorType, hdr.bitDepth)
		rb := acquirePNGDecRowBuf((maxRowBytes + 1) * 2)
		defer releasePNGDecRowBuf(rb)
		buf := rb.buf
		for pass := range 7 {
			pw := pngAdam7Dim(hdr.width, pngAdam7StartX[pass], pngAdam7StepX[pass])
			ph := pngAdam7Dim(hdr.height, pngAdam7StartY[pass], pngAdam7StepY[pass])
			if pw <= 0 || ph <= 0 {
				continue
			}
			rowBytes := pngScanlineBytes(pw, hdr.colorType, hdr.bitDepth)
			curBuf := buf[:rowBytes+1]
			prevBuf := buf[maxRowBytes+1 : maxRowBytes+1+rowBytes+1]
			stepX := pngAdam7StepX[pass]
			startX := pngAdam7StartX[pass]
			stepY := pngAdam7StepY[pass]
			startY := pngAdam7StartY[pass]
			for py := range ph {
				if py&31 == 0 {
					if cerr := ctx.Err(); cerr != nil {
						surf.Release()
						return nil, cerr
					}
				}
				if _, rerr := io.ReadFull(zr, curBuf); rerr != nil {
					surf.Release()
					return nil, errPNGCorrupt
				}
				ft := curBuf[0]
				if ft > 4 {
					surf.Release()
					return nil, errPNGCorrupt
				}
				curRow := curBuf[1:]
				if py == 0 {
					UnfilterPNGRow(ft, curRow, nil, bpp)
				} else {
					UnfilterPNGRow(ft, curRow, prevBuf[1:], bpp)
				}
				dy := startY + py*stepY
				dstRow := surf.Data[dy*surf.Stride:]
				if directGray16 {
					decodePNGScanlineToGray16(dstRow, curRow, pw, startX, stepX)
				} else if isRGBA16 {
					if !decodePNGScanlineToRGBA16(dstRow, curRow, pw, startX, stepX, &hdr) {
						opaque = false
					}
				} else {
					rowOpaque, derr := decodePNGScanlineToRGBA8(dstRow, curRow, pw, startX, stepX, &hdr, &palPremul, palOpaque)
					if derr != nil {
						surf.Release()
						return nil, derr
					}
					if !rowOpaque {
						opaque = false
					}
				}
				curBuf, prevBuf = prevBuf, curBuf
			}
		}
	}
	var drain [1]byte
	n, derr := zr.Read(drain[:])
	if n != 0 || (derr != nil && derr != io.EOF) {
		surf.Release()
		return nil, errPNGCorrupt
	}
	surf.Opaque = opaque
	return surf, nil
}

// decodePNGToNRGBAInternal 执行PNG块解析、自研zlib流解压、SIMD逆滤波并直写普通或池化非预乘NRGBA8缓冲
// 入参: ctx 取消Context, data PNG原始字节切片, pooled 是否使用分档缓冲池分配
// 返回: *NRGBAImage 非预乘图像, error 解码或取消错误
func decodePNGToNRGBAInternal(ctx context.Context, data []byte, pooled bool) (*NRGBAImage, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var hdr pngDecHeader
	if err := parsePNGChunks(data, &hdr); err != nil {
		return nil, err
	}
	if !pngValidateDecodedBounds(&hdr) {
		return nil, errPNGCorrupt
	}
	stride, total, err := surfaceByteLayout(hdr.width, hdr.height, PixelRGBA8Premul)
	if err != nil {
		return nil, err
	}
	var out *NRGBAImage
	if pooled {
		buf, pb, gen := globalSurfacePool.get(total)
		out = &NRGBAImage{Width: hdr.width, Height: hdr.height, Stride: stride, Data: buf, pooled: pb, poolGen: gen}
	} else {
		out = &NRGBAImage{Width: hdr.width, Height: hdr.height, Stride: stride, Data: make([]byte, total)}
	}
	var palNRGBA [256]uint32
	palOpaque := true
	if hdr.colorType == pngDecColorIndexed {
		for i := range hdr.palLen {
			a := byte(255)
			if hdr.hasTRNS && i < hdr.trnsAlphaN {
				a = hdr.trnsAlpha[i]
			}
			if a < 255 {
				palOpaque = false
			}
			r, g, b := hdr.palRGB[i][0], hdr.palRGB[i][1], hdr.palRGB[i][2]
			palNRGBA[i] = uint32(r) | uint32(g)<<8 | uint32(b)<<16 | uint32(a)<<24
		}
	}
	ir := pngIDATReader{data: data, spans: hdr.idatSpans}
	zr, err := AcquireZlibReader(&ir)
	if err != nil {
		out.Release()
		return nil, err
	}
	defer ReleaseZlibReader(zr)
	bpp := pngBytesPerPixel(hdr.colorType, hdr.bitDepth)
	opaque := true
	if hdr.interlace == 0 {
		rowBytes := pngScanlineBytes(hdr.width, hdr.colorType, hdr.bitDepth)
		rb := acquirePNGDecRowBuf((rowBytes + 1) * 2)
		defer releasePNGDecRowBuf(rb)
		buf := rb.buf
		curBuf := buf[:rowBytes+1]
		prevBuf := buf[rowBytes+1:]
		for y := range hdr.height {
			if y&31 == 0 {
				if cerr := ctx.Err(); cerr != nil {
					out.Release()
					return nil, cerr
				}
			}
			if _, rerr := io.ReadFull(zr, curBuf); rerr != nil {
				out.Release()
				return nil, errPNGCorrupt
			}
			ft := curBuf[0]
			if ft > 4 {
				out.Release()
				return nil, errPNGCorrupt
			}
			curRow := curBuf[1:]
			if y == 0 {
				UnfilterPNGRow(ft, curRow, nil, bpp)
			} else {
				UnfilterPNGRow(ft, curRow, prevBuf[1:], bpp)
			}
			dstRow := out.Data[y*out.Stride:]
			rowOpaque, derr := decodePNGScanlineToNRGBA8(dstRow, curRow, hdr.width, 0, 1, &hdr, &palNRGBA, palOpaque)
			if derr != nil {
				out.Release()
				return nil, derr
			}
			if !rowOpaque {
				opaque = false
			}
			curBuf, prevBuf = prevBuf, curBuf
		}
	} else {
		maxRowBytes := pngScanlineBytes(hdr.width, hdr.colorType, hdr.bitDepth)
		rb := acquirePNGDecRowBuf((maxRowBytes + 1) * 2)
		defer releasePNGDecRowBuf(rb)
		buf := rb.buf
		for pass := range 7 {
			pw := pngAdam7Dim(hdr.width, pngAdam7StartX[pass], pngAdam7StepX[pass])
			ph := pngAdam7Dim(hdr.height, pngAdam7StartY[pass], pngAdam7StepY[pass])
			if pw <= 0 || ph <= 0 {
				continue
			}
			rowBytes := pngScanlineBytes(pw, hdr.colorType, hdr.bitDepth)
			curBuf := buf[:rowBytes+1]
			prevBuf := buf[maxRowBytes+1 : maxRowBytes+1+rowBytes+1]
			stepX := pngAdam7StepX[pass]
			startX := pngAdam7StartX[pass]
			stepY := pngAdam7StepY[pass]
			startY := pngAdam7StartY[pass]
			for py := range ph {
				if py&31 == 0 {
					if cerr := ctx.Err(); cerr != nil {
						out.Release()
						return nil, cerr
					}
				}
				if _, rerr := io.ReadFull(zr, curBuf); rerr != nil {
					out.Release()
					return nil, errPNGCorrupt
				}
				ft := curBuf[0]
				if ft > 4 {
					out.Release()
					return nil, errPNGCorrupt
				}
				curRow := curBuf[1:]
				if py == 0 {
					UnfilterPNGRow(ft, curRow, nil, bpp)
				} else {
					UnfilterPNGRow(ft, curRow, prevBuf[1:], bpp)
				}
				dy := startY + py*stepY
				dstRow := out.Data[dy*out.Stride:]
				rowOpaque, derr := decodePNGScanlineToNRGBA8(dstRow, curRow, pw, startX, stepX, &hdr, &palNRGBA, palOpaque)
				if derr != nil {
					out.Release()
					return nil, derr
				}
				if !rowOpaque {
					opaque = false
				}
				curBuf, prevBuf = prevBuf, curBuf
			}
		}
	}
	var drain [1]byte
	n, derr := zr.Read(drain[:])
	if n != 0 || (derr != nil && derr != io.EOF) {
		out.Release()
		return nil, errPNGCorrupt
	}
	space := resolvePNGColorSpace(&hdr)
	if !space.IsSRGB() {
		if err := convertNRGBAToSRGB(ctx, out, space); err != nil {
			out.Release()
			return nil, err
		}
	}
	out.Opaque = opaque
	return out, nil
}

// parsePNGChunks 校验PNG魔数、IHDR、PLTE、tRNS、色彩配置块、IDAT、IEND结构顺序与关键块CRC-32校验和
// 入参: data PNG字节流, hdr 输出头结构指针
// 返回: error 语法或校验错误
func parsePNGChunks(data []byte, hdr *pngDecHeader) error {
	if len(data) < 33 || string(data[:8]) != string(pngDecSignature[:]) {
		return errPNGCorrupt
	}
	hdr.idatSpans = hdr.idatInline[:0]
	pos := 8
	seenIHDR := false
	seenIDAT := false
	prevIsIDAT := false
	seenIEND := false
	for pos+12 <= len(data) {
		uLen := binary.BigEndian.Uint32(data[pos:])
		if uLen > 0x7FFFFFFF || int(uLen) > len(data)-pos-12 {
			return errPNGCorrupt
		}
		chunkLen := int(uLen)
		typStart := pos + 4
		dataStart := pos + 8
		dataEnd := dataStart + chunkLen
		wantCRC := binary.BigEndian.Uint32(data[dataEnd:])
		typ := string(data[typStart:dataStart])
		if !seenIHDR {
			if typ != "IHDR" || chunkLen != 13 {
				return errPNGCorrupt
			}
			if crc32.ChecksumIEEE(data[typStart:dataEnd]) != wantCRC {
				return errPNGCorrupt
			}
			uw := binary.BigEndian.Uint32(data[dataStart:])
			uh := binary.BigEndian.Uint32(data[dataStart+4:])
			bd := data[dataStart+8]
			ct := data[dataStart+9]
			comp := data[dataStart+10]
			flt := data[dataStart+11]
			inter := data[dataStart+12]
			if uw == 0 || uw > 0x7FFFFFFF || uh == 0 || uh > 0x7FFFFFFF || comp != 0 || flt != 0 || inter > 1 || !validPNGDepthColor(ct, bd) {
				return errPNGCorrupt
			}
			hdr.width = int(uw)
			hdr.height = int(uh)
			hdr.bitDepth = bd
			hdr.colorType = ct
			hdr.interlace = inter
			seenIHDR = true
			pos = dataEnd + 4
			continue
		}
		switch typ {
		case "IHDR":
			return errPNGCorrupt
		case "PLTE":
			if seenIDAT || hdr.hasPLTE || hdr.hasTRNS || hdr.colorType == pngDecColorGray || hdr.colorType == pngDecColorGrayAlpha {
				return errPNGCorrupt
			}
			if crc32.ChecksumIEEE(data[typStart:dataEnd]) != wantCRC {
				return errPNGCorrupt
			}
			if chunkLen == 0 || chunkLen%3 != 0 || chunkLen > 768 {
				return errPNGCorrupt
			}
			n := chunkLen / 3
			if hdr.colorType == pngDecColorIndexed && n > (1<<hdr.bitDepth) {
				return errPNGCorrupt
			}
			hdr.hasPLTE = true
			hdr.palLen = n
			for i := range n {
				hdr.palRGB[i] = [3]byte{data[dataStart+i*3], data[dataStart+i*3+1], data[dataStart+i*3+2]}
			}
		case "tRNS":
			if seenIDAT || hdr.hasTRNS {
				return errPNGCorrupt
			}
			if crc32.ChecksumIEEE(data[typStart:dataEnd]) != wantCRC {
				return errPNGCorrupt
			}
			switch hdr.colorType {
			case pngDecColorGray:
				if chunkLen != 2 {
					return errPNGCorrupt
				}
				hdr.trnsGray = binary.BigEndian.Uint16(data[dataStart:])
				hdr.hasTRNS = true
			case pngDecColorRGB:
				if chunkLen != 6 {
					return errPNGCorrupt
				}
				hdr.trnsR = binary.BigEndian.Uint16(data[dataStart:])
				hdr.trnsG = binary.BigEndian.Uint16(data[dataStart+2:])
				hdr.trnsB = binary.BigEndian.Uint16(data[dataStart+4:])
				hdr.hasTRNS = true
			case pngDecColorIndexed:
				if !hdr.hasPLTE || chunkLen > hdr.palLen {
					return errPNGCorrupt
				}
				copy(hdr.trnsAlpha[:chunkLen], data[dataStart:dataEnd])
				hdr.trnsAlphaN = chunkLen
				hdr.hasTRNS = true
			default:
				return errPNGCorrupt
			}
		case "sRGB":
			if !seenIDAT && !hdr.hasPLTE && !hdr.hasSRGB && chunkLen == 1 && data[dataStart] <= 3 && crc32.ChecksumIEEE(data[typStart:dataEnd]) == wantCRC {
				hdr.hasSRGB = true
				hdr.srgbIntent = data[dataStart]
			}
		case "gAMA":
			if !seenIDAT && !hdr.hasPLTE && !hdr.hasGAMA && chunkLen == 4 && crc32.ChecksumIEEE(data[typStart:dataEnd]) == wantCRC {
				if g := binary.BigEndian.Uint32(data[dataStart:]); g > 0 {
					hdr.hasGAMA = true
					hdr.gammaRaw = g
				}
			}
		case "cHRM":
			if !seenIDAT && !hdr.hasPLTE && !hdr.hasCHRM && chunkLen == 32 && crc32.ChecksumIEEE(data[typStart:dataEnd]) == wantCRC {
				for i := range 8 {
					hdr.chrm[i] = binary.BigEndian.Uint32(data[dataStart+i*4:])
				}
				hdr.hasCHRM = true
			}
		case "iCCP":
			if !seenIDAT && !hdr.hasPLTE && !hdr.hasICCP && chunkLen >= 4 && crc32.ChecksumIEEE(data[typStart:dataEnd]) == wantCRC {
				if nul := bytes.IndexByte(data[dataStart:dataEnd], 0); nul >= 1 && nul <= 79 && dataStart+nul+2 < dataEnd && data[dataStart+nul+1] == 0 {
					hdr.hasICCP = true
					hdr.iccpZlib = data[dataStart+nul+2 : dataEnd]
				}
			}
		case "IDAT":
			if seenIDAT && !prevIsIDAT {
				return errPNGCorrupt
			}
			if crc32.ChecksumIEEE(data[typStart:dataEnd]) != wantCRC {
				return errPNGCorrupt
			}
			seenIDAT = true
			if chunkLen > 0 {
				hdr.idatSpans = append(hdr.idatSpans, pngDecChunkSpan{start: dataStart, end: dataEnd})
				hdr.idatBytes += uint64(chunkLen)
			}
		case "IEND":
			if chunkLen != 0 || crc32.ChecksumIEEE(data[typStart:dataEnd]) != wantCRC {
				return errPNGCorrupt
			}
			seenIEND = true
		default:
			if data[typStart]&0x20 == 0 {
				return errPNGCorrupt
			}
		}
		if seenIEND {
			break
		}
		prevIsIDAT = typ == "IDAT"
		pos = dataEnd + 4
	}
	if !seenIHDR || !seenIEND || len(hdr.idatSpans) == 0 {
		return errPNGCorrupt
	}
	if hdr.colorType == pngDecColorIndexed && !hdr.hasPLTE {
		return errPNGCorrupt
	}
	return nil
}

// pngAdam7Dim 无溢出计算Adam7交错子通道在指定轴上的有效像素尺寸
// 入参: n 原始图像轴尺寸, start 通道起始偏移, step 通道采样步长
// 返回: int 子通道有效像素数
func pngAdam7Dim(n, start, step int) int {
	if n <= start {
		return 0
	}
	return 1 + (n-1-start)/step
}

// validPNGDepthColor 按RFC 2083表1校验PNG色彩类型与位深度组合是否合法
// 入参: ct 色彩类型, bd 位深度
// 返回: bool 是否合法
func validPNGDepthColor(ct, bd byte) bool {
	switch ct {
	case pngDecColorGray:
		return bd == 1 || bd == 2 || bd == 4 || bd == 8 || bd == 16
	case pngDecColorRGB, pngDecColorGrayAlpha, pngDecColorRGBA:
		return bd == 8 || bd == 16
	case pngDecColorIndexed:
		return bd == 1 || bd == 2 || bd == 4 || bd == 8
	default:
		return false
	}
}

// pngBytesPerPixel 返回RFC 2083滤波使用的每像素最小字节跨度bpp
// 入参: ct 色彩类型, bd 位深度
// 返回: int 每像素滤波字节跨度
func pngBytesPerPixel(ct, bd byte) int {
	ch := 1
	switch ct {
	case pngDecColorRGB:
		ch = 3
	case pngDecColorGrayAlpha:
		ch = 2
	case pngDecColorRGBA:
		ch = 4
	}
	return max(1, (ch*int(bd)+7)/8)
}

// pngScanlineBytesU64 按uint64返回指定像素宽度的单行原始PNG扫描线字节数（不含滤镜类型首字节）
// 入参: w 扫描线像素数, ct 色彩类型, bd 位深度
// 返回: uint64 扫描线字节数
func pngScanlineBytesU64(w int, ct, bd byte) uint64 {
	ch := uint64(1)
	switch ct {
	case pngDecColorRGB:
		ch = 3
	case pngDecColorGrayAlpha:
		ch = 2
	case pngDecColorRGBA:
		ch = 4
	}
	return (uint64(w)*ch*uint64(bd) + 7) >> 3
}

// pngScanlineBytes 返回指定像素宽度的单行原始PNG扫描线字节数（不含滤镜类型首字节）
// 入参: w 扫描线像素数, ct 色彩类型, bd 位深度
// 返回: int 扫描线字节数
func pngScanlineBytes(w int, ct, bd byte) int {
	return int(pngScanlineBytesU64(w, ct, bd))
}

// pngValidateDecodedBounds 在分配像素缓冲前按行缓冲可寻址上限与RFC 1951 DEFLATE最大压缩比物理极限校验图像尺寸与IDAT总字节
// 入参: hdr 已解析的PNG头元数据
// 返回: bool 尺寸与压缩流规模是否在物理可行范围内
func pngValidateDecodedBounds(hdr *pngDecHeader) bool {
	if hdr.width <= 0 || hdr.height <= 0 || hdr.idatBytes <= 6 {
		return false
	}
	maxRow := pngScanlineBytesU64(hdr.width, hdr.colorType, hdr.bitDepth)
	if maxRow >= surfaceMaxAllocBytes/2 {
		return false
	}
	var wantRaw uint64
	if hdr.interlace == 0 {
		lineBytes := maxRow + 1
		if uint64(hdr.height) > math.MaxUint64/lineBytes {
			return false
		}
		wantRaw = lineBytes * uint64(hdr.height)
	} else {
		for pass := range 7 {
			pw := pngAdam7Dim(hdr.width, pngAdam7StartX[pass], pngAdam7StepX[pass])
			ph := pngAdam7Dim(hdr.height, pngAdam7StartY[pass], pngAdam7StepY[pass])
			if pw <= 0 || ph <= 0 {
				continue
			}
			lineBytes := pngScanlineBytesU64(pw, hdr.colorType, hdr.bitDepth) + 1
			if uint64(ph) > math.MaxUint64/lineBytes {
				return false
			}
			passBytes := lineBytes * uint64(ph)
			if wantRaw > math.MaxUint64-passBytes {
				return false
			}
			wantRaw += passBytes
		}
	}
	deflateBytes := hdr.idatBytes - 6
	if deflateBytes <= math.MaxUint64/1032 && wantRaw > deflateBytes*1032 {
		return false
	}
	return true
}

// decodePNGScanlineToRGBA8 将单行逆滤波后的PNG扫描线按任意色彩类型与位深精准解码并预乘写入RGBA8行
// 入参: dstRow 目标RGBA8行起始切片, srcRow 逆滤波源行, w 像素数, startX 起始目标像素X, stepX 目标像素步进, hdr PNG头, palPremul 预乘调色板表, palOpaque 调色板是否全不透明
// 返回: bool 本行是否全不透明, error 越界索引等解码错误
func decodePNGScanlineToRGBA8(dstRow, srcRow []byte, w, startX, stepX int, hdr *pngDecHeader, palPremul *[256]uint32, palOpaque bool) (bool, error) {
	ct, bd := hdr.colorType, hdr.bitDepth
	stepB := stepX * 4
	do := startX * 4
	switch ct {
	case pngDecColorRGBA:
		if bd == 8 {
			if stepX == 1 {
				return simdPremulNRGBA8Row(dstRow[do:], srcRow, w), nil
			}
			allOpaque := true
			so := 0
			for range w {
				r, g, b, a := srcRow[so], srcRow[so+1], srcRow[so+2], srcRow[so+3]
				so += 4
				if a == 255 {
					dstRow[do] = r
					dstRow[do+1] = g
					dstRow[do+2] = b
					dstRow[do+3] = 255
				} else if a == 0 {
					allOpaque = false
					dstRow[do] = 0
					dstRow[do+1] = 0
					dstRow[do+2] = 0
					dstRow[do+3] = 0
				} else {
					allOpaque = false
					a32 := uint32(a)
					dstRow[do] = uint8(div255(uint32(r) * a32))
					dstRow[do+1] = uint8(div255(uint32(g) * a32))
					dstRow[do+2] = uint8(div255(uint32(b) * a32))
					dstRow[do+3] = a
				}
				do += stepB
			}
			return allOpaque, nil
		}
		allOpaque := true
		so := 0
		for range w {
			r16 := uint32(binary.BigEndian.Uint16(srcRow[so:]))
			g16 := uint32(binary.BigEndian.Uint16(srcRow[so+2:]))
			b16 := uint32(binary.BigEndian.Uint16(srcRow[so+4:]))
			a16 := uint32(binary.BigEndian.Uint16(srcRow[so+6:]))
			so += 8
			if a16 == 0xFFFF {
				dstRow[do] = byte((r16*255 + 32768) / 65535)
				dstRow[do+1] = byte((g16*255 + 32768) / 65535)
				dstRow[do+2] = byte((b16*255 + 32768) / 65535)
				dstRow[do+3] = 255
			} else if a16 == 0 {
				allOpaque = false
				dstRow[do] = 0
				dstRow[do+1] = 0
				dstRow[do+2] = 0
				dstRow[do+3] = 0
			} else {
				allOpaque = false
				pr := (r16*a16 + 32767) / 65535
				pg := (g16*a16 + 32767) / 65535
				pb := (b16*a16 + 32767) / 65535
				dstRow[do] = byte((pr*255 + 32768) / 65535)
				dstRow[do+1] = byte((pg*255 + 32768) / 65535)
				dstRow[do+2] = byte((pb*255 + 32768) / 65535)
				dstRow[do+3] = byte((a16*255 + 32768) / 65535)
			}
			do += stepB
		}
		return allOpaque, nil
	case pngDecColorRGB:
		if bd == 8 {
			if !hdr.hasTRNS {
				if stepX == 1 {
					simdUnpackRGB24ToRGBA8(dstRow[do:], srcRow, w)
					return true, nil
				}
				so := 0
				for range w {
					dstRow[do] = srcRow[so]
					dstRow[do+1] = srcRow[so+1]
					dstRow[do+2] = srcRow[so+2]
					dstRow[do+3] = 255
					so += 3
					do += stepB
				}
				return true, nil
			}
			allOpaque := true
			so := 0
			for range w {
				r, g, b := srcRow[so], srcRow[so+1], srcRow[so+2]
				so += 3
				if uint16(r) == hdr.trnsR && uint16(g) == hdr.trnsG && uint16(b) == hdr.trnsB {
					allOpaque = false
					dstRow[do] = 0
					dstRow[do+1] = 0
					dstRow[do+2] = 0
					dstRow[do+3] = 0
				} else {
					dstRow[do] = r
					dstRow[do+1] = g
					dstRow[do+2] = b
					dstRow[do+3] = 255
				}
				do += stepB
			}
			return allOpaque, nil
		}
		allOpaque := true
		so := 0
		for range w {
			r16 := binary.BigEndian.Uint16(srcRow[so:])
			g16 := binary.BigEndian.Uint16(srcRow[so+2:])
			b16 := binary.BigEndian.Uint16(srcRow[so+4:])
			so += 6
			if hdr.hasTRNS && r16 == hdr.trnsR && g16 == hdr.trnsG && b16 == hdr.trnsB {
				allOpaque = false
				dstRow[do] = 0
				dstRow[do+1] = 0
				dstRow[do+2] = 0
				dstRow[do+3] = 0
			} else {
				dstRow[do] = byte((uint32(r16)*255 + 32768) / 65535)
				dstRow[do+1] = byte((uint32(g16)*255 + 32768) / 65535)
				dstRow[do+2] = byte((uint32(b16)*255 + 32768) / 65535)
				dstRow[do+3] = 255
			}
			do += stepB
		}
		return allOpaque, nil
	case pngDecColorIndexed:
		palLen := hdr.palLen
		switch bd {
		case 8:
			if palLen == 256 {
				for x := range w {
					binary.LittleEndian.PutUint32(dstRow[do:], palPremul[srcRow[x]])
					do += stepB
				}
			} else {
				for x := range w {
					idx := srcRow[x]
					if int(idx) >= palLen {
						return false, errPNGCorrupt
					}
					binary.LittleEndian.PutUint32(dstRow[do:], palPremul[idx])
					do += stepB
				}
			}
		case 4:
			for x := range w {
				b := srcRow[x>>1]
				var idx byte
				if x&1 == 0 {
					idx = b >> 4
				} else {
					idx = b & 0x0F
				}
				if int(idx) >= palLen {
					return false, errPNGCorrupt
				}
				binary.LittleEndian.PutUint32(dstRow[do:], palPremul[idx])
				do += stepB
			}
		case 2:
			for x := range w {
				idx := (srcRow[x>>2] >> uint(6-(x&3)*2)) & 0x03
				if int(idx) >= palLen {
					return false, errPNGCorrupt
				}
				binary.LittleEndian.PutUint32(dstRow[do:], palPremul[idx])
				do += stepB
			}
		case 1:
			for x := range w {
				idx := (srcRow[x>>3] >> uint(7-(x&7))) & 0x01
				if int(idx) >= palLen {
					return false, errPNGCorrupt
				}
				binary.LittleEndian.PutUint32(dstRow[do:], palPremul[idx])
				do += stepB
			}
		}
		return palOpaque, nil
	case pngDecColorGray:
		allOpaque := true
		switch bd {
		case 8:
			for x := range w {
				v := srcRow[x]
				if hdr.hasTRNS && uint16(v) == hdr.trnsGray {
					allOpaque = false
					binary.LittleEndian.PutUint32(dstRow[do:], 0)
				} else {
					binary.LittleEndian.PutUint32(dstRow[do:], uint32(v)|uint32(v)<<8|uint32(v)<<16|0xFF000000)
				}
				do += stepB
			}
		case 16:
			so := 0
			for range w {
				v16 := binary.BigEndian.Uint16(srcRow[so:])
				so += 2
				if hdr.hasTRNS && v16 == hdr.trnsGray {
					allOpaque = false
					binary.LittleEndian.PutUint32(dstRow[do:], 0)
				} else {
					v := (uint32(v16)*255 + 32768) / 65535
					binary.LittleEndian.PutUint32(dstRow[do:], v|v<<8|v<<16|0xFF000000)
				}
				do += stepB
			}
		case 4:
			for x := range w {
				b := srcRow[x>>1]
				var raw byte
				if x&1 == 0 {
					raw = b >> 4
				} else {
					raw = b & 0x0F
				}
				if hdr.hasTRNS && uint16(raw) == hdr.trnsGray {
					allOpaque = false
					binary.LittleEndian.PutUint32(dstRow[do:], 0)
				} else {
					v := uint32(raw * 17)
					binary.LittleEndian.PutUint32(dstRow[do:], v|v<<8|v<<16|0xFF000000)
				}
				do += stepB
			}
		case 2:
			for x := range w {
				raw := (srcRow[x>>2] >> uint(6-(x&3)*2)) & 0x03
				if hdr.hasTRNS && uint16(raw) == hdr.trnsGray {
					allOpaque = false
					binary.LittleEndian.PutUint32(dstRow[do:], 0)
				} else {
					v := uint32(raw * 85)
					binary.LittleEndian.PutUint32(dstRow[do:], v|v<<8|v<<16|0xFF000000)
				}
				do += stepB
			}
		case 1:
			for x := range w {
				raw := (srcRow[x>>3] >> uint(7-(x&7))) & 0x01
				if hdr.hasTRNS && uint16(raw) == hdr.trnsGray {
					allOpaque = false
					binary.LittleEndian.PutUint32(dstRow[do:], 0)
				} else if raw != 0 {
					binary.LittleEndian.PutUint32(dstRow[do:], 0xFFFFFFFF)
				} else {
					binary.LittleEndian.PutUint32(dstRow[do:], 0xFF000000)
				}
				do += stepB
			}
		}
		return allOpaque, nil
	case pngDecColorGrayAlpha:
		allOpaque := true
		so := 0
		for range w {
			if bd == 16 {
				g16 := uint32(binary.BigEndian.Uint16(srcRow[so:]))
				a16 := uint32(binary.BigEndian.Uint16(srcRow[so+2:]))
				so += 4
				if a16 == 0xFFFF {
					v := byte((g16*255 + 32768) / 65535)
					dstRow[do], dstRow[do+1], dstRow[do+2], dstRow[do+3] = v, v, v, 255
				} else if a16 == 0 {
					allOpaque = false
					binary.LittleEndian.PutUint32(dstRow[do:], 0)
				} else {
					allOpaque = false
					pg := (g16*a16 + 32767) / 65535
					v := byte((pg*255 + 32768) / 65535)
					dstRow[do], dstRow[do+1], dstRow[do+2], dstRow[do+3] = v, v, v, byte((a16*255+32768)/65535)
				}
				do += stepB
				continue
			}
			g, a := srcRow[so], srcRow[so+1]
			so += 2
			if a == 255 {
				dstRow[do] = g
				dstRow[do+1] = g
				dstRow[do+2] = g
				dstRow[do+3] = 255
			} else if a == 0 {
				allOpaque = false
				binary.LittleEndian.PutUint32(dstRow[do:], 0)
			} else {
				allOpaque = false
				v := uint8(div255(uint32(g) * uint32(a)))
				dstRow[do] = v
				dstRow[do+1] = v
				dstRow[do+2] = v
				dstRow[do+3] = a
			}
			do += stepB
		}
		return allOpaque, nil
	}
	return true, nil
}

// decodePNGScanlineToNRGBA8 将单行逆滤波后的PNG扫描线按任意色彩类型与位深精准解码为非预乘NRGBA8行
// 入参: dstRow 目标NRGBA8行起始切片, srcRow 逆滤波源行, w 像素数, startX 起始目标像素X, stepX 目标像素步进, hdr PNG头, palNRGBA 非预乘调色板表, palOpaque 调色板是否全不透明
// 返回: bool 本行是否全不透明, error 越界索引等解码错误
func decodePNGScanlineToNRGBA8(dstRow, srcRow []byte, w, startX, stepX int, hdr *pngDecHeader, palNRGBA *[256]uint32, palOpaque bool) (bool, error) {
	ct, bd := hdr.colorType, hdr.bitDepth
	stepB := stepX * 4
	do := startX * 4
	switch ct {
	case pngDecColorRGBA:
		if bd == 8 {
			if stepX == 1 {
				copy(dstRow[do:do+w*4], srcRow[:w*4])
				return simdRGBAAllOpaque(srcRow[:w*4]), nil
			}
			allOpaque := true
			so := 0
			for range w {
				r, g, b, a := srcRow[so], srcRow[so+1], srcRow[so+2], srcRow[so+3]
				so += 4
				if a != 255 {
					allOpaque = false
				}
				dstRow[do], dstRow[do+1], dstRow[do+2], dstRow[do+3] = r, g, b, a
				do += stepB
			}
			return allOpaque, nil
		}
		allOpaque := true
		so := 0
		for range w {
			r16 := uint32(binary.BigEndian.Uint16(srcRow[so:]))
			g16 := uint32(binary.BigEndian.Uint16(srcRow[so+2:]))
			b16 := uint32(binary.BigEndian.Uint16(srcRow[so+4:]))
			a16 := uint32(binary.BigEndian.Uint16(srcRow[so+6:]))
			so += 8
			a8 := byte((a16*255 + 32768) / 65535)
			if a8 != 255 {
				allOpaque = false
			}
			dstRow[do] = byte((r16*255 + 32768) / 65535)
			dstRow[do+1] = byte((g16*255 + 32768) / 65535)
			dstRow[do+2] = byte((b16*255 + 32768) / 65535)
			dstRow[do+3] = a8
			do += stepB
		}
		return allOpaque, nil
	case pngDecColorRGB:
		if bd == 8 {
			if !hdr.hasTRNS {
				if stepX == 1 {
					simdUnpackRGB24ToRGBA8(dstRow[do:], srcRow, w)
					return true, nil
				}
				so := 0
				for range w {
					dstRow[do], dstRow[do+1], dstRow[do+2], dstRow[do+3] = srcRow[so], srcRow[so+1], srcRow[so+2], 255
					so += 3
					do += stepB
				}
				return true, nil
			}
			allOpaque := true
			so := 0
			for range w {
				r, g, b := srcRow[so], srcRow[so+1], srcRow[so+2]
				so += 3
				a := byte(255)
				if uint16(r) == hdr.trnsR && uint16(g) == hdr.trnsG && uint16(b) == hdr.trnsB {
					allOpaque = false
					a = 0
				}
				dstRow[do], dstRow[do+1], dstRow[do+2], dstRow[do+3] = r, g, b, a
				do += stepB
			}
			return allOpaque, nil
		}
		allOpaque := true
		so := 0
		for range w {
			r16 := binary.BigEndian.Uint16(srcRow[so:])
			g16 := binary.BigEndian.Uint16(srcRow[so+2:])
			b16 := binary.BigEndian.Uint16(srcRow[so+4:])
			so += 6
			a := byte(255)
			if hdr.hasTRNS && r16 == hdr.trnsR && g16 == hdr.trnsG && b16 == hdr.trnsB {
				allOpaque = false
				a = 0
			}
			dstRow[do] = byte((uint32(r16)*255 + 32768) / 65535)
			dstRow[do+1] = byte((uint32(g16)*255 + 32768) / 65535)
			dstRow[do+2] = byte((uint32(b16)*255 + 32768) / 65535)
			dstRow[do+3] = a
			do += stepB
		}
		return allOpaque, nil
	case pngDecColorIndexed:
		palLen := hdr.palLen
		switch bd {
		case 8:
			if palLen == 256 {
				for x := range w {
					binary.LittleEndian.PutUint32(dstRow[do:], palNRGBA[srcRow[x]])
					do += stepB
				}
			} else {
				for x := range w {
					idx := srcRow[x]
					if int(idx) >= palLen {
						return false, errPNGCorrupt
					}
					binary.LittleEndian.PutUint32(dstRow[do:], palNRGBA[idx])
					do += stepB
				}
			}
		case 4:
			for x := range w {
				b := srcRow[x>>1]
				var idx byte
				if x&1 == 0 {
					idx = b >> 4
				} else {
					idx = b & 0x0F
				}
				if int(idx) >= palLen {
					return false, errPNGCorrupt
				}
				binary.LittleEndian.PutUint32(dstRow[do:], palNRGBA[idx])
				do += stepB
			}
		case 2:
			for x := range w {
				idx := (srcRow[x>>2] >> uint(6-(x&3)*2)) & 0x03
				if int(idx) >= palLen {
					return false, errPNGCorrupt
				}
				binary.LittleEndian.PutUint32(dstRow[do:], palNRGBA[idx])
				do += stepB
			}
		case 1:
			for x := range w {
				idx := (srcRow[x>>3] >> uint(7-(x&7))) & 0x01
				if int(idx) >= palLen {
					return false, errPNGCorrupt
				}
				binary.LittleEndian.PutUint32(dstRow[do:], palNRGBA[idx])
				do += stepB
			}
		}
		return palOpaque, nil
	case pngDecColorGray:
		allOpaque := true
		switch bd {
		case 8:
			for x := range w {
				v := srcRow[x]
				a := uint32(0xFF000000)
				if hdr.hasTRNS && uint16(v) == hdr.trnsGray {
					allOpaque = false
					a = 0
				}
				binary.LittleEndian.PutUint32(dstRow[do:], uint32(v)|uint32(v)<<8|uint32(v)<<16|a)
				do += stepB
			}
		case 16:
			so := 0
			for range w {
				v16 := binary.BigEndian.Uint16(srcRow[so:])
				so += 2
				a := uint32(0xFF000000)
				if hdr.hasTRNS && v16 == hdr.trnsGray {
					allOpaque = false
					a = 0
				}
				v := (uint32(v16)*255 + 32768) / 65535
				binary.LittleEndian.PutUint32(dstRow[do:], v|v<<8|v<<16|a)
				do += stepB
			}
		case 4:
			for x := range w {
				b := srcRow[x>>1]
				var raw byte
				if x&1 == 0 {
					raw = b >> 4
				} else {
					raw = b & 0x0F
				}
				a := uint32(0xFF000000)
				if hdr.hasTRNS && uint16(raw) == hdr.trnsGray {
					allOpaque = false
					a = 0
				}
				v := uint32(raw * 17)
				binary.LittleEndian.PutUint32(dstRow[do:], v|v<<8|v<<16|a)
				do += stepB
			}
		case 2:
			for x := range w {
				raw := (srcRow[x>>2] >> uint(6-(x&3)*2)) & 0x03
				a := uint32(0xFF000000)
				if hdr.hasTRNS && uint16(raw) == hdr.trnsGray {
					allOpaque = false
					a = 0
				}
				v := uint32(raw * 85)
				binary.LittleEndian.PutUint32(dstRow[do:], v|v<<8|v<<16|a)
				do += stepB
			}
		case 1:
			for x := range w {
				raw := (srcRow[x>>3] >> uint(7-(x&7))) & 0x01
				a := uint32(0xFF000000)
				if hdr.hasTRNS && uint16(raw) == hdr.trnsGray {
					allOpaque = false
					a = 0
				}
				v := uint32(0)
				if raw != 0 {
					v = 0x00FFFFFF
				}
				binary.LittleEndian.PutUint32(dstRow[do:], v|a)
				do += stepB
			}
		}
		return allOpaque, nil
	case pngDecColorGrayAlpha:
		allOpaque := true
		so := 0
		for range w {
			if bd == 16 {
				g16 := uint32(binary.BigEndian.Uint16(srcRow[so:]))
				a16 := uint32(binary.BigEndian.Uint16(srcRow[so+2:]))
				so += 4
				v := byte((g16*255 + 32768) / 65535)
				a := byte((a16*255 + 32768) / 65535)
				if a != 255 {
					allOpaque = false
				}
				dstRow[do], dstRow[do+1], dstRow[do+2], dstRow[do+3] = v, v, v, a
				do += stepB
				continue
			}
			g, a := srcRow[so], srcRow[so+1]
			so += 2
			if a != 255 {
				allOpaque = false
			}
			dstRow[do], dstRow[do+1], dstRow[do+2], dstRow[do+3] = g, g, g, a
			do += stepB
		}
		return allOpaque, nil
	}
	return true, nil
}

// decodePNGScanlineToGray16 将16位大端灰度PNG扫描线无损写入PixelGray16小端行
// 入参: dstRow 目标PixelGray16行, srcRow 逆滤波大端源行, w 像素数, startX 起始目标X, stepX 步长
func decodePNGScanlineToGray16(dstRow, srcRow []byte, w, startX, stepX int) {
	do := startX * 2
	stepB := stepX * 2
	so := 0
	for range w {
		binary.LittleEndian.PutUint16(dstRow[do:], binary.BigEndian.Uint16(srcRow[so:]))
		so += 2
		do += stepB
	}
}

// decodePNGScanlineToRGBA16 将16位PNG扫描线无损解码并预乘写入PixelRGBA16Premul小端行
// 入参: dstRow 目标RGBA16行, srcRow 逆滤波大端源行, w 像素数, startX 起始目标X, stepX 步长, hdr PNG头
// 返回: bool 本行是否全不透明
func decodePNGScanlineToRGBA16(dstRow, srcRow []byte, w, startX, stepX int, hdr *pngDecHeader) bool {
	do := startX * 8
	stepB := stepX * 8
	allOpaque := true
	so := 0
	switch hdr.colorType {
	case pngDecColorRGBA:
		for range w {
			r16 := uint32(binary.BigEndian.Uint16(srcRow[so:]))
			g16 := uint32(binary.BigEndian.Uint16(srcRow[so+2:]))
			b16 := uint32(binary.BigEndian.Uint16(srcRow[so+4:]))
			a16 := uint32(binary.BigEndian.Uint16(srcRow[so+6:]))
			so += 8
			if a16 == 0xFFFF {
				binary.LittleEndian.PutUint16(dstRow[do:], uint16(r16))
				binary.LittleEndian.PutUint16(dstRow[do+2:], uint16(g16))
				binary.LittleEndian.PutUint16(dstRow[do+4:], uint16(b16))
				binary.LittleEndian.PutUint16(dstRow[do+6:], 0xFFFF)
			} else if a16 == 0 {
				allOpaque = false
				binary.LittleEndian.PutUint64(dstRow[do:], 0)
			} else {
				allOpaque = false
				binary.LittleEndian.PutUint16(dstRow[do:], uint16((r16*a16+32767)/65535))
				binary.LittleEndian.PutUint16(dstRow[do+2:], uint16((g16*a16+32767)/65535))
				binary.LittleEndian.PutUint16(dstRow[do+4:], uint16((b16*a16+32767)/65535))
				binary.LittleEndian.PutUint16(dstRow[do+6:], uint16(a16))
			}
			do += stepB
		}
	case pngDecColorRGB:
		for range w {
			r16 := binary.BigEndian.Uint16(srcRow[so:])
			g16 := binary.BigEndian.Uint16(srcRow[so+2:])
			b16 := binary.BigEndian.Uint16(srcRow[so+4:])
			so += 6
			if hdr.hasTRNS && r16 == hdr.trnsR && g16 == hdr.trnsG && b16 == hdr.trnsB {
				allOpaque = false
				binary.LittleEndian.PutUint64(dstRow[do:], 0)
			} else {
				binary.LittleEndian.PutUint16(dstRow[do:], r16)
				binary.LittleEndian.PutUint16(dstRow[do+2:], g16)
				binary.LittleEndian.PutUint16(dstRow[do+4:], b16)
				binary.LittleEndian.PutUint16(dstRow[do+6:], 0xFFFF)
			}
			do += stepB
		}
	case pngDecColorGray:
		for range w {
			v16 := binary.BigEndian.Uint16(srcRow[so:])
			so += 2
			if hdr.hasTRNS && v16 == hdr.trnsGray {
				allOpaque = false
				binary.LittleEndian.PutUint64(dstRow[do:], 0)
			} else {
				binary.LittleEndian.PutUint16(dstRow[do:], v16)
				binary.LittleEndian.PutUint16(dstRow[do+2:], v16)
				binary.LittleEndian.PutUint16(dstRow[do+4:], v16)
				binary.LittleEndian.PutUint16(dstRow[do+6:], 0xFFFF)
			}
			do += stepB
		}
	case pngDecColorGrayAlpha:
		for range w {
			g16 := uint32(binary.BigEndian.Uint16(srcRow[so:]))
			a16 := uint32(binary.BigEndian.Uint16(srcRow[so+2:]))
			so += 4
			if a16 == 0xFFFF {
				binary.LittleEndian.PutUint16(dstRow[do:], uint16(g16))
				binary.LittleEndian.PutUint16(dstRow[do+2:], uint16(g16))
				binary.LittleEndian.PutUint16(dstRow[do+4:], uint16(g16))
				binary.LittleEndian.PutUint16(dstRow[do+6:], 0xFFFF)
			} else if a16 == 0 {
				allOpaque = false
				binary.LittleEndian.PutUint64(dstRow[do:], 0)
			} else {
				allOpaque = false
				pg := uint16((g16*a16 + 32767) / 65535)
				binary.LittleEndian.PutUint16(dstRow[do:], pg)
				binary.LittleEndian.PutUint16(dstRow[do+2:], pg)
				binary.LittleEndian.PutUint16(dstRow[do+4:], pg)
				binary.LittleEndian.PutUint16(dstRow[do+6:], uint16(a16))
			}
			do += stepB
		}
	}
	return allOpaque
}

// resolvePNGColorSpace 按PNG规范优先级(iCCP > sRGB > cHRM/gAMA > sRGB)推导解码色彩空间
// 入参: hdr 已解析PNG头
// 返回: ColorSpace 目标色彩空间
func resolvePNGColorSpace(hdr *pngDecHeader) ColorSpace {
	isGray := hdr.colorType == pngDecColorGray || hdr.colorType == pngDecColorGrayAlpha
	if hdr.hasICCP && len(hdr.iccpZlib) > 0 {
		if icc, ok := decompressPNGICCP(hdr.iccpZlib); ok {
			if cs, cok := parsePNGICCColorSpace(icc, isGray); cok {
				return cs
			}
		}
	}
	if hdr.hasSRGB {
		return SRGB()
	}
	if hdr.hasCHRM && !isGray {
		if cs, ok := buildPNGCHRMColorSpace(hdr.chrm, hdr.hasGAMA, hdr.gammaRaw); ok {
			return cs
		}
	}
	if hdr.hasGAMA && hdr.gammaRaw > 0 {
		decGamma := 100000.0 / float64(hdr.gammaRaw)
		if math.Abs(decGamma-1.0) <= 1e-4 {
			return LinearSRGB()
		}
		return GammaColorSpace(decGamma)
	}
	return SRGB()
}

// decompressPNGICCP 使用自研ZlibReader解压iCCP载荷并受4MiB安全上限保护
// 入参: zdata zlib压缩ICC字节切片
// 返回: []byte 解压后的ICC字节, bool 是否成功
func decompressPNGICCP(zdata []byte) ([]byte, bool) {
	zr, err := AcquireZlibReader(bytes.NewReader(zdata))
	if err != nil {
		return nil, false
	}
	defer ReleaseZlibReader(zr)
	out, err := io.ReadAll(io.LimitReader(zr, pngMaxICCPBytes+1))
	if err != nil || len(out) < 132 || len(out) > pngMaxICCPBytes {
		return nil, false
	}
	return out, true
}

// parsePNGICCColorSpace 解析标准ICC v2/v4 Matrix-TRC RGB或Gray配置文件为ColorSpace
// 入参: icc 原始ICC字节, isGray PNG图像是否为灰度类型
// 返回: ColorSpace 色彩空间, bool 是否成功解析
func parsePNGICCColorSpace(icc []byte, isGray bool) (ColorSpace, bool) {
	if len(icc) < 132 || string(icc[36:40]) != "acsp" {
		return ColorSpace{}, false
	}
	csSig := string(icc[16:20])
	pcsSig := string(icc[20:24])
	if pcsSig != "XYZ " {
		return ColorSpace{}, false
	}
	if isGray {
		if csSig != "GRAY" {
			return ColorSpace{}, false
		}
	} else if csSig != "RGB " {
		return ColorSpace{}, false
	}
	rawTagCount := binary.BigEndian.Uint32(icc[128:132])
	if rawTagCount == 0 || rawTagCount > 256 || uint64(rawTagCount) > uint64(len(icc)-132)/12 {
		return ColorSpace{}, false
	}
	tagCount := int(rawTagCount)
	findTag := func(sig string) []byte {
		for i := range tagCount {
			base := 132 + i*12
			if string(icc[base:base+4]) == sig {
				off := binary.BigEndian.Uint32(icc[base+4 : base+8])
				sz := binary.BigEndian.Uint32(icc[base+8 : base+12])
				if off >= 128 && sz > 0 && uint64(off)+uint64(sz) <= uint64(len(icc)) {
					return icc[int(off) : int(off)+int(sz)]
				}
			}
		}
		return nil
	}
	if csSig == "GRAY" {
		ktrc, ok := parseICCToneCurve(findTag("kTRC"))
		if !ok {
			return ColorSpace{}, false
		}
		id := [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
		tr := &pngColorTransform{
			isGray: true,
			trc:    [3]pngToneCurve{ktrc, ktrc, ktrc},
			toSRGB: id,
			fmSRGB: id,
		}
		return ColorSpace{Transform: tr}, true
	}
	rx, okR := parseICCXYZ(findTag("rXYZ"))
	gx, okG := parseICCXYZ(findTag("gXYZ"))
	bx, okB := parseICCXYZ(findTag("bXYZ"))
	rt, okRT := parseICCToneCurve(findTag("rTRC"))
	gt, okGT := parseICCToneCurve(findTag("gTRC"))
	bt, okBT := parseICCToneCurve(findTag("bTRC"))
	if !okR || !okG || !okB || !okRT || !okGT || !okBT {
		return ColorSpace{}, false
	}
	d50Mat := [3][3]float64{
		{rx[0], gx[0], bx[0]},
		{rx[1], gx[1], bx[1]},
		{rx[2], gx[2], bx[2]},
	}
	d50ToSRGB := [3][3]float64{
		{3.1338561, -1.6168665, -0.4906147},
		{-0.9787684, 1.9161415, 0.0334540},
		{0.0719453, -0.2289914, 1.4052427},
	}
	toSRGB := mul3x3(d50ToSRGB, d50Mat)
	fmSRGB, invOK := invert3x3(toSRGB)
	if !invOK {
		return ColorSpace{}, false
	}
	tr := &pngColorTransform{
		trc:    [3]pngToneCurve{rt, gt, bt},
		toSRGB: toSRGB,
		fmSRGB: fmSRGB,
	}
	return ColorSpace{Transform: tr}, true
}

// parseICCXYZ 解析ICC XYZType标签中的单个s15Fixed16三元组
// 入参: raw 标签字节切片
// 返回: [3]float64 CIE XYZ坐标, bool 是否合法
func parseICCXYZ(raw []byte) ([3]float64, bool) {
	if len(raw) < 20 || string(raw[:4]) != "XYZ " {
		return [3]float64{}, false
	}
	x := float64(int32(binary.BigEndian.Uint32(raw[8:12]))) / 65536.0
	y := float64(int32(binary.BigEndian.Uint32(raw[12:16]))) / 65536.0
	z := float64(int32(binary.BigEndian.Uint32(raw[16:20]))) / 65536.0
	return [3]float64{x, y, z}, true
}

// parseICCToneCurve 解析ICC curv或para传递曲线标签
// 入参: raw 标签字节切片
// 返回: pngToneCurve 传递曲线, bool 是否合法
func parseICCToneCurve(raw []byte) (pngToneCurve, bool) {
	if len(raw) < 12 {
		return pngToneCurve{}, false
	}
	switch string(raw[:4]) {
	case "curv":
		count := binary.BigEndian.Uint32(raw[8:12])
		if count == 0 {
			return pngToneCurve{kind: pngCurveIdentity}, true
		}
		if uint64(count) > uint64(len(raw)-12)/2 {
			return pngToneCurve{}, false
		}
		n := int(count)
		if n == 1 {
			g := float64(binary.BigEndian.Uint16(raw[12:14])) / 256.0
			if g <= 0 {
				return pngToneCurve{}, false
			}
			return pngToneCurve{kind: pngCurveGamma, gamma: g}, true
		}
		lut := make([]uint16, n)
		for i := range n {
			lut[i] = binary.BigEndian.Uint16(raw[12+i*2:])
		}
		return pngToneCurve{kind: pngCurveLUT, lut: lut}, true
	case "para":
		ft := binary.BigEndian.Uint16(raw[8:10])
		need := 1
		switch ft {
		case 0:
			need = 1
		case 1:
			need = 3
		case 2:
			need = 4
		case 3:
			need = 5
		case 4:
			need = 7
		default:
			return pngToneCurve{}, false
		}
		if len(raw) < 12+need*4 {
			return pngToneCurve{}, false
		}
		var p [7]float64
		for i := range need {
			p[i] = float64(int32(binary.BigEndian.Uint32(raw[12+i*4:]))) / 65536.0
		}
		if p[0] <= 0 {
			return pngToneCurve{}, false
		}
		switch ft {
		case 0:
			return pngToneCurve{kind: pngCurveGamma, gamma: p[0]}, true
		case 1:
			return pngToneCurve{kind: pngCurvePara1, gamma: p[0], a: p[1], b: p[2]}, true
		case 2:
			return pngToneCurve{kind: pngCurvePara2, gamma: p[0], a: p[1], b: p[2], c: p[3]}, true
		case 3:
			return pngToneCurve{kind: pngCurvePara3, gamma: p[0], a: p[1], b: p[2], c: p[3], d: p[4]}, true
		case 4:
			return pngToneCurve{kind: pngCurvePara4, gamma: p[0], a: p[1], b: p[2], c: p[3], d: p[4], e: p[5], f: p[6]}, true
		}
	}
	return pngToneCurve{}, false
}

// buildPNGCHRMColorSpace 由PNG cHRM原色白点与可选gAMA块构建精确ColorSpace
// 入参: chrm 8个十万分比色度值, hasGAMA 是否含gAMA块, gammaRaw gAMA原始值
// 返回: ColorSpace 色彩空间, bool 是否合法有效
func buildPNGCHRMColorSpace(chrm [8]uint32, hasGAMA bool, gammaRaw uint32) (ColorSpace, bool) {
	wx, wy := float64(chrm[0])/100000.0, float64(chrm[1])/100000.0
	rx, ry := float64(chrm[2])/100000.0, float64(chrm[3])/100000.0
	gx, gy := float64(chrm[4])/100000.0, float64(chrm[5])/100000.0
	bx, by := float64(chrm[6])/100000.0, float64(chrm[7])/100000.0
	if wx <= 0 || wy <= 1e-6 || rx <= 0 || ry <= 1e-6 || gx <= 0 || gy <= 1e-6 || bx <= 0 || by <= 1e-6 {
		return ColorSpace{}, false
	}
	pMat := [3][3]float64{
		{rx / ry, gx / gy, bx / by},
		{1, 1, 1},
		{(1 - rx - ry) / ry, (1 - gx - gy) / gy, (1 - bx - by) / by},
	}
	pInv, ok := invert3x3(pMat)
	if !ok {
		return ColorSpace{}, false
	}
	wXYZ := [3]float64{wx / wy, 1, (1 - wx - wy) / wy}
	sVec := mul3x3Vec(pInv, wXYZ)
	if sVec[0] <= 0 || sVec[1] <= 0 || sVec[2] <= 0 {
		return ColorSpace{}, false
	}
	var rgbToXYZ [3][3]float64
	for r := range 3 {
		for c := range 3 {
			rgbToXYZ[r][c] = pMat[r][c] * sVec[c]
		}
	}
	d65 := [3]float64{0.95047, 1.0, 1.08883}
	adapt, aok := bradfordAdapt3x3(wXYZ, d65)
	if !aok {
		return ColorSpace{}, false
	}
	xyz65ToSRGB := [3][3]float64{
		{3.2404542, -1.5371385, -0.4985314},
		{-0.9692660, 1.8760108, 0.0415560},
		{0.0556434, -0.2040259, 1.0572252},
	}
	toSRGB := mul3x3(xyz65ToSRGB, mul3x3(adapt, rgbToXYZ))
	fmSRGB, invOK := invert3x3(toSRGB)
	if !invOK {
		return ColorSpace{}, false
	}
	isIdentity := true
	for r := range 3 {
		for c := range 3 {
			want := 0.0
			if r == c {
				want = 1.0
			}
			if math.Abs(toSRGB[r][c]-want) > 1e-3 {
				isIdentity = false
				break
			}
		}
	}
	if isIdentity {
		if hasGAMA && gammaRaw > 0 {
			decGamma := 100000.0 / float64(gammaRaw)
			if math.Abs(decGamma-1.0) <= 1e-4 {
				return LinearSRGB(), true
			}
			return GammaColorSpace(decGamma), true
		}
		return SRGB(), true
	}
	curve := pngToneCurve{kind: pngCurveSRGB}
	if hasGAMA && gammaRaw > 0 {
		decGamma := 100000.0 / float64(gammaRaw)
		if math.Abs(decGamma-1.0) <= 1e-4 {
			curve = pngToneCurve{kind: pngCurveIdentity}
		} else {
			curve = pngToneCurve{kind: pngCurveGamma, gamma: decGamma}
		}
	}
	tr := &pngColorTransform{
		trc:    [3]pngToneCurve{curve, curve, curve},
		toSRGB: toSRGB,
		fmSRGB: fmSRGB,
	}
	return ColorSpace{Transform: tr}, true
}

// bradfordAdapt3x3 计算从源白点XYZ到目标白点XYZ的Bradford色度适应3x3矩阵
// 入参: srcW 源白点XYZ, dstW 目标白点XYZ
// 返回: [3][3]float64 色度适应矩阵, bool 是否有效
func bradfordAdapt3x3(srcW, dstW [3]float64) ([3][3]float64, bool) {
	mb := [3][3]float64{
		{0.8951, 0.2664, -0.1614},
		{-0.7502, 1.7135, 0.0367},
		{0.0389, -0.0685, 1.0296},
	}
	mbInv := [3][3]float64{
		{0.9869929, -0.1470543, 0.1599627},
		{0.4323053, 0.5183603, 0.0492912},
		{-0.0085287, 0.0400428, 0.9684867},
	}
	sc := mul3x3Vec(mb, srcW)
	dc := mul3x3Vec(mb, dstW)
	if math.Abs(sc[0]) < 1e-9 || math.Abs(sc[1]) < 1e-9 || math.Abs(sc[2]) < 1e-9 {
		return [3][3]float64{}, false
	}
	diag := [3][3]float64{
		{dc[0] / sc[0], 0, 0},
		{0, dc[1] / sc[1], 0},
		{0, 0, dc[2] / sc[2]},
	}
	return mul3x3(mbInv, mul3x3(diag, mb)), true
}

// mul3x3 计算两个3x3浮点矩阵的乘积
// 入参: a 左矩阵, b 右矩阵
// 返回: [3][3]float64 乘积矩阵
func mul3x3(a, b [3][3]float64) [3][3]float64 {
	var out [3][3]float64
	for r := range 3 {
		for c := range 3 {
			out[r][c] = a[r][0]*b[0][c] + a[r][1]*b[1][c] + a[r][2]*b[2][c]
		}
	}
	return out
}

// mul3x3Vec 计算3x3矩阵左乘三维列向量
// 入参: m 矩阵, v 列向量
// 返回: [3]float64 结果向量
func mul3x3Vec(m [3][3]float64, v [3]float64) [3]float64 {
	return [3]float64{
		m[0][0]*v[0] + m[0][1]*v[1] + m[0][2]*v[2],
		m[1][0]*v[0] + m[1][1]*v[1] + m[1][2]*v[2],
		m[2][0]*v[0] + m[2][1]*v[1] + m[2][2]*v[2],
	}
}

// invert3x3 计算3x3矩阵的逆矩阵
// 入参: m 输入矩阵
// 返回: [3][3]float64 逆矩阵, bool 是否可逆
func invert3x3(m [3][3]float64) ([3][3]float64, bool) {
	c00 := m[1][1]*m[2][2] - m[1][2]*m[2][1]
	c01 := -(m[1][0]*m[2][2] - m[1][2]*m[2][0])
	c02 := m[1][0]*m[2][1] - m[1][1]*m[2][0]
	det := m[0][0]*c00 + m[0][1]*c01 + m[0][2]*c02
	if math.Abs(det) < 1e-12 || math.IsNaN(det) || math.IsInf(det, 0) {
		return [3][3]float64{}, false
	}
	inv := 1.0 / det
	return [3][3]float64{
		{c00 * inv, -(m[0][1]*m[2][2] - m[0][2]*m[2][1]) * inv, (m[0][1]*m[1][2] - m[0][2]*m[1][1]) * inv},
		{c01 * inv, (m[0][0]*m[2][2] - m[0][2]*m[2][0]) * inv, -(m[0][0]*m[1][2] - m[0][2]*m[1][0]) * inv},
		{c02 * inv, -(m[0][0]*m[2][1] - m[0][1]*m[2][0]) * inv, (m[0][0]*m[1][1] - m[0][1]*m[1][0]) * inv},
	}, true
}

// convertNRGBAToSRGB 将非sRGB色彩空间的NRGBAImage像素原地转换到标准sRGB
// 入参: ctx 取消上下文, img 非预乘8位图像, srcSpace 源色彩空间
// 返回: error 取消错误
func convertNRGBAToSRGB(ctx context.Context, img *NRGBAImage, srcSpace ColorSpace) error {
	srgb := SRGB()
	for y := range img.Height {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		row := img.Data[y*img.Stride : y*img.Stride+img.Width*4]
		for x := 0; x < len(row); x += 4 {
			c := Color{
				R: float32(row[x]) / 255.0,
				G: float32(row[x+1]) / 255.0,
				B: float32(row[x+2]) / 255.0,
				A: 1,
			}
			out := srgb.FromLinear(srcSpace.ToLinear(c))
			row[x] = clampByte(float64(out.R) * 255.0)
			row[x+1] = clampByte(float64(out.G) * 255.0)
			row[x+2] = clampByte(float64(out.B) * 255.0)
		}
	}
	return nil
}

// eval 将编码分量经单通道传递曲线解码为线性亮度
// 入参: v 编码分量
// 返回: float64 线性分量
func (tc pngToneCurve) eval(v float64) float64 {
	if v <= 0 {
		return 0
	}
	if v >= 1 && tc.kind == pngCurveLUT {
		return float64(tc.lut[len(tc.lut)-1]) / 65535.0
	}
	switch tc.kind {
	case pngCurveIdentity:
		return v
	case pngCurveSRGB:
		return srgbToLinear(v)
	case pngCurveGamma:
		return math.Pow(v, tc.gamma)
	case pngCurvePara1:
		if tc.a*v+tc.b <= 0 {
			return 0
		}
		return math.Pow(tc.a*v+tc.b, tc.gamma)
	case pngCurvePara2:
		if tc.a*v+tc.b <= 0 {
			return tc.c
		}
		return math.Pow(tc.a*v+tc.b, tc.gamma) + tc.c
	case pngCurvePara3:
		if v >= tc.d {
			if tc.a*v+tc.b <= 0 {
				return 0
			}
			return math.Pow(tc.a*v+tc.b, tc.gamma)
		}
		return tc.c * v
	case pngCurvePara4:
		if v >= tc.d {
			if tc.a*v+tc.b <= 0 {
				return tc.e
			}
			return math.Pow(tc.a*v+tc.b, tc.gamma) + tc.e
		}
		return tc.c*v + tc.f
	case pngCurveLUT:
		pos := v * float64(len(tc.lut)-1)
		i := int(pos)
		if i >= len(tc.lut)-1 {
			return float64(tc.lut[len(tc.lut)-1]) / 65535.0
		}
		t := pos - float64(i)
		y0 := float64(tc.lut[i]) / 65535.0
		y1 := float64(tc.lut[i+1]) / 65535.0
		return y0 + (y1-y0)*t
	default:
		return srgbToLinear(v)
	}
}

// evalInv 将线性亮度经逆传递曲线编码回目标空间分量
// 入参: y 线性亮度
// 返回: float64 编码分量
func (tc pngToneCurve) evalInv(y float64) float64 {
	if y <= 0 {
		return 0
	}
	switch tc.kind {
	case pngCurveIdentity:
		return y
	case pngCurveSRGB:
		return linearToSRGB(y)
	case pngCurveGamma:
		return math.Pow(y, 1.0/tc.gamma)
	case pngCurveLUT:
		lo, hi := 0.0, 1.0
		for range 16 {
			mid := (lo + hi) * 0.5
			if tc.eval(mid) < y {
				lo = mid
			} else {
				hi = mid
			}
		}
		return (lo + hi) * 0.5
	default:
		lo, hi := 0.0, 1.0
		if y > 1 {
			hi = 2.0
		}
		for range 20 {
			mid := (lo + hi) * 0.5
			if tc.eval(mid) < y {
				lo = mid
			} else {
				hi = mid
			}
		}
		return (lo + hi) * 0.5
	}
}

// ToLinearSRGB 将PNG色彩配置空间中的分量转换到线性sRGB
// 入参: components 源色彩分量切片, intent 渲染意图
// 返回: [3]float64 线性sRGB三元组, error 转换错误
func (t *pngColorTransform) ToLinearSRGB(components []float64, _ RenderingIntent) ([3]float64, error) {
	if len(components) < 1 {
		return [3]float64{}, ErrInvalid
	}
	if t.isGray {
		y := t.trc[0].eval(components[0])
		return [3]float64{y, y, y}, nil
	}
	if len(components) < 3 {
		return [3]float64{}, ErrInvalid
	}
	lin := [3]float64{
		t.trc[0].eval(components[0]),
		t.trc[1].eval(components[1]),
		t.trc[2].eval(components[2]),
	}
	return mul3x3Vec(t.toSRGB, lin), nil
}

// FromLinearSRGB 将线性sRGB颜色转换回PNG色彩配置空间分量
// 入参: rgb 线性sRGB三元组, intent 渲染意图
// 返回: []float64 目标色彩分量切片, error 转换错误
func (t *pngColorTransform) FromLinearSRGB(rgb [3]float64, _ RenderingIntent) ([]float64, error) {
	if t.isGray {
		y := t.trc[0].evalInv(0.2126*rgb[0] + 0.7152*rgb[1] + 0.0722*rgb[2])
		return []float64{y, y, y}, nil
	}
	lin := mul3x3Vec(t.fmSRGB, rgb)
	return []float64{
		t.trc[0].evalInv(lin[0]),
		t.trc[1].evalInv(lin[1]),
		t.trc[2].evalInv(lin[2]),
	}, nil
}

// Release 幂等归还由池借用的NRGBA像素底层缓冲，普通NRGBAImage调用为空操作
func (n *NRGBAImage) Release() {
	if n == nil || n.pooled == nil {
		return
	}
	h := n.pooled
	gen := n.poolGen
	n.pooled = nil
	n.poolGen = 0
	n.Data = nil
	n.Width = 0
	n.Height = 0
	n.Stride = 0
	n.Opaque = false
	globalSurfacePool.put(h, gen)
}

// AsNRGBA 零拷贝返回标准库*image.NRGBA视图
// 返回: *image.NRGBA 共享像素视图
func (n *NRGBAImage) AsNRGBA() *image.NRGBA {
	if n == nil || n.Width <= 0 || n.Height <= 0 || n.Stride < n.Width*4 || len(n.Data) < (n.Height-1)*n.Stride+n.Width*4 {
		return nil
	}
	return &image.NRGBA{Pix: n.Data, Stride: n.Stride, Rect: image.Rect(0, 0, n.Width, n.Height)}
}

// Read 按顺序从多个IDAT块载荷中零拷贝读取字节流供ZlibReader消费
// 入参: p 目标读入切片
// 返回: int 读取字节数, error 读取结束标志
func (r *pngIDATReader) Read(p []byte) (int, error) {
	total := 0
	for len(p) > 0 {
		for r.idx < len(r.spans) && r.off >= r.spans[r.idx].end-r.spans[r.idx].start {
			r.idx++
			r.off = 0
		}
		if r.idx >= len(r.spans) {
			if total == 0 {
				return 0, io.EOF
			}
			return total, nil
		}
		sp := r.spans[r.idx]
		n := copy(p, r.data[sp.start+r.off:sp.end])
		r.off += n
		p = p[n:]
		total += n
	}
	return total, nil
}
