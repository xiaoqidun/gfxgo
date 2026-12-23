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
	"errors"
	"hash/crc32"
	"io"
	"math"
)

// RFC 2083 PNG色彩类型常量
const (
	pngDecColorGray      = 0
	pngDecColorRGB       = 2
	pngDecColorIndexed   = 3
	pngDecColorGrayAlpha = 4
	pngDecColorRGBA      = 6
)

// PNG签名魔数、解码错误与Adam7交错参数表
var (
	pngDecSignature = [8]byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}
	errPNGCorrupt   = errors.New("gfxgo: invalid png data")
	pngAdam7StartX  = [7]int{0, 4, 0, 2, 0, 1, 0}
	pngAdam7StartY  = [7]int{0, 0, 4, 0, 2, 0, 1}
	pngAdam7StepX   = [7]int{8, 8, 4, 4, 2, 2, 1}
	pngAdam7StepY   = [7]int{8, 8, 8, 4, 4, 2, 2}
)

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

// pngDecHeader 保存IHDR、PLTE、tRNS与IDAT切片元数据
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
	idatSpans  []pngDecChunkSpan
	idatInline [8]pngDecChunkSpan
	idatBytes  uint64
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
	format := PixelRGBA8Premul
	directGray8 := hdr.colorType == pngDecColorGray && hdr.bitDepth == 8 && !hdr.hasTRNS && hdr.interlace == 0
	directGray1 := hdr.colorType == pngDecColorGray && hdr.bitDepth == 1 && !hdr.hasTRNS && hdr.interlace == 0
	if directGray8 {
		format = PixelGray8
	} else if directGray1 {
		format = PixelGray1
	}
	var surf *Surface
	var err error
	if pooled {
		surf, err = acquireSurfaceRaw(hdr.width, hdr.height, format, SRGB())
	} else {
		surf, err = NewSurface(hdr.width, hdr.height, format, SRGB())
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
		buf := make([]byte, (rowBytes+1)*2)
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
		buf := make([]byte, (maxRowBytes+1)*2)
		for pass := range 7 {
			pw := (hdr.width - pngAdam7StartX[pass] + pngAdam7StepX[pass] - 1) / pngAdam7StepX[pass]
			ph := (hdr.height - pngAdam7StartY[pass] + pngAdam7StepY[pass] - 1) / pngAdam7StepY[pass]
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
				rowOpaque, derr := decodePNGScanlineToRGBA8(dstRow, curRow, pw, startX, stepX, &hdr, &palPremul, palOpaque)
				if derr != nil {
					surf.Release()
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
		surf.Release()
		return nil, errPNGCorrupt
	}
	surf.Opaque = opaque
	return surf, nil
}

// parsePNGChunks 校验PNG魔数、IHDR、PLTE、tRNS、IDAT、IEND结构与关键块CRC-32校验和
// 入参: data PNG字节流, hdr 输出头结构指针
// 返回: error 语法或校验错误
func parsePNGChunks(data []byte, hdr *pngDecHeader) error {
	if len(data) < 33 || string(data[:8]) != string(pngDecSignature[:]) {
		return errPNGCorrupt
	}
	hdr.idatSpans = hdr.idatInline[:0]
	pos := 8
	seenIHDR := false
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
			if crc32.ChecksumIEEE(data[typStart:dataEnd]) != wantCRC {
				return errPNGCorrupt
			}
			if chunkLen == 0 || chunkLen%3 != 0 || chunkLen > 768 {
				return errPNGCorrupt
			}
			n := chunkLen / 3
			hdr.hasPLTE = true
			hdr.palLen = n
			for i := range n {
				hdr.palRGB[i] = [3]byte{data[dataStart+i*3], data[dataStart+i*3+1], data[dataStart+i*3+2]}
			}
		case "tRNS":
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
		case "IDAT":
			if crc32.ChecksumIEEE(data[typStart:dataEnd]) != wantCRC {
				return errPNGCorrupt
			}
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
			pw := (hdr.width - pngAdam7StartX[pass] + pngAdam7StepX[pass] - 1) / pngAdam7StepX[pass]
			ph := (hdr.height - pngAdam7StartY[pass] + pngAdam7StepY[pass] - 1) / pngAdam7StepY[pass]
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
			if stepX == 1 && simdRGBAAllOpaque(srcRow[:w*4]) {
				copy(dstRow[do:do+w*4], srcRow[:w*4])
				return true, nil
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
				so := 0
				if stepX == 1 {
					_ = dstRow[do+w*4-1]
					_ = srcRow[w*3-1]
					for range w {
						dstRow[do] = srcRow[so]
						dstRow[do+1] = srcRow[so+1]
						dstRow[do+2] = srcRow[so+2]
						dstRow[do+3] = 255
						so += 3
						do += 4
					}
					return true, nil
				}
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
