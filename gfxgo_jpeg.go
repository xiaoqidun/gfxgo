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
	"image"
	"io"
	"math/bits"
	"runtime"
	"sync"
)

// JPEGEncodeOptions 定义严格遵循ITU-T T.81标准的JPEG编码参数
// Quality非正时默认75（范围1..100），Workers非正时按核数自动并行，OptimizeCoding启用二遍最优Huffman表，ExtraSegments紧跟SOI原样写入
type JPEGEncodeOptions struct {
	Quality        int
	Workers        int
	OptimizeCoding bool
	ExtraSegments  [][]byte
}

// jpegHuffSpec 描述DHT段所需的各码长符号计数与符号序列
type jpegHuffSpec struct {
	bits [16]uint8
	vals []uint8
}

// jpegHuffLUT 将每个8位Huffman符号打包为码字与码长以支持单次查表输出
type jpegHuffLUT [256]uint32

// jpegQuantTable 预存ZigZag量化值、半步长与32位无除法倒数以消除硬件除法
type jpegQuantTable struct {
	zz    [64]uint8
	half  [64]int32
	recip [64]uint64
}

// jpegBitWriter 实现MSB-first 64位累加器与SWAR 0xFF字节填充的JPEG熵流写入器
type jpegBitWriter struct {
	dst   io.Writer
	acc   uint64
	nbits uint
	n     int
	buf   [16384 + 32]byte
	err   error
}

// jpegStripeFreq 保存单个条带统计的四张Huffman符号频次表
type jpegStripeFreq struct {
	dcLum   [16]uint32
	acLum   [256]uint32
	dcChrom [16]uint32
	acChrom [256]uint32
}

// ITU-T T.81标准ZigZag映射、IJG量化表、Annex K.3标准Huffman规范、色域查找表与位写入器池
var (
	jpegNaturalOrder = [64]uint8{
		0, 1, 8, 16, 9, 2, 3, 10,
		17, 24, 32, 25, 18, 11, 4, 5,
		12, 19, 26, 33, 40, 48, 41, 34,
		27, 20, 13, 6, 7, 14, 21, 28,
		35, 42, 49, 56, 57, 50, 43, 36,
		29, 22, 15, 23, 30, 37, 44, 51,
		58, 59, 52, 45, 38, 31, 39, 46,
		53, 60, 61, 54, 47, 55, 62, 63,
	}
	jpegStdLumQuant = [64]uint8{
		16, 11, 10, 16, 24, 40, 51, 61,
		12, 12, 14, 19, 26, 58, 60, 55,
		14, 13, 16, 24, 40, 57, 69, 56,
		14, 17, 22, 29, 51, 87, 80, 62,
		18, 22, 37, 56, 68, 109, 103, 77,
		24, 35, 55, 64, 81, 104, 113, 92,
		49, 64, 78, 87, 103, 121, 120, 101,
		72, 92, 95, 98, 112, 100, 103, 99,
	}
	jpegStdChromQuant = [64]uint8{
		17, 18, 24, 47, 99, 99, 99, 99,
		18, 21, 26, 66, 99, 99, 99, 99,
		24, 26, 56, 99, 99, 99, 99, 99,
		47, 66, 99, 99, 99, 99, 99, 99,
		99, 99, 99, 99, 99, 99, 99, 99,
		99, 99, 99, 99, 99, 99, 99, 99,
		99, 99, 99, 99, 99, 99, 99, 99,
		99, 99, 99, 99, 99, 99, 99, 99,
	}
	jpegStdDCLumSpec = jpegHuffSpec{
		bits: [16]uint8{0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0},
		vals: []uint8{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
	}
	jpegStdDCChromSpec = jpegHuffSpec{
		bits: [16]uint8{0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0},
		vals: []uint8{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
	}
	jpegStdACLumSpec = jpegHuffSpec{
		bits: [16]uint8{0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125},
		vals: []uint8{
			0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
			0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
			0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
			0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
			0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
			0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
			0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
			0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
			0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
			0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
			0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
			0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
			0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
			0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
			0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
			0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
			0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
			0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
			0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
			0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
			0xf9, 0xfa,
		},
	}
	jpegStdACChromSpec = jpegHuffSpec{
		bits: [16]uint8{0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119},
		vals: []uint8{
			0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
			0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
			0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
			0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
			0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
			0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
			0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
			0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
			0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
			0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
			0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
			0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
			0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
			0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
			0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
			0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
			0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
			0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
			0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
			0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
			0xf9, 0xfa,
		},
	}
	jpegStdDCLumLUT   jpegHuffLUT
	jpegStdDCChromLUT jpegHuffLUT
	jpegStdACLumLUT   jpegHuffLUT
	jpegStdACChromLUT jpegHuffLUT
	jpegYR            [256]int32
	jpegYG            [256]int32
	jpegYB            [256]int32
	jpegCbR           [256]int32
	jpegCbG           [256]int32
	jpegCbBCrR        [256]int32
	jpegCrG           [256]int32
	jpegCrB           [256]int32
	jpegBitWriterPool = sync.Pool{
		New: func() any {
			return &jpegBitWriter{}
		},
	}
)

// init 预建8x256色域转换查表与ITU-T T.81标准Huffman编码查找表
func init() {
	for i := range 256 {
		v := int32(i)
		jpegYR[i] = 19595 * v
		jpegYG[i] = 38470 * v
		jpegYB[i] = 7471*v + 32768 - (128 << 16)
		jpegCbR[i] = -11058 * v
		jpegCbG[i] = -21710 * v
		jpegCbBCrR[i] = 32768 * v
		jpegCrG[i] = -27439 * v
		jpegCrB[i] = -5329 * v
	}
	jpegStdDCLumLUT = buildJPEGHuffLUT(jpegStdDCLumSpec)
	jpegStdDCChromLUT = buildJPEGHuffLUT(jpegStdDCChromSpec)
	jpegStdACLumLUT = buildJPEGHuffLUT(jpegStdACLumSpec)
	jpegStdACChromLUT = buildJPEGHuffLUT(jpegStdACChromSpec)
}

// EncodeJPEG 按ITU-T T.81标准编码基线JPEG图像（彩色4:2:0，灰度单通道）
// 入参: w 输出流, img 源图像, opts 编码选项
// 返回: error 编码或写入错误
func EncodeJPEG(w io.Writer, img image.Image, opts JPEGEncodeOptions) error {
	return EncodeJPEGContext(context.Background(), w, img, opts)
}

// EncodeJPEGContext 按ITU-T T.81标准编码基线JPEG图像并响应Context取消
// 入参: ctx 取消Context, w 输出流, img 源图像, opts 编码选项
// 返回: error 编码、写入或取消错误
func EncodeJPEGContext(ctx context.Context, w io.Writer, img image.Image, opts JPEGEncodeOptions) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil || img == nil {
		return ErrInvalid
	}
	bounds := img.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	if width <= 0 || height <= 0 || width > 65535 || height > 65535 {
		return ErrInvalid
	}
	switch src := img.(type) {
	case *image.RGBA:
		if !validImagePixBuffer(src.Pix, src.PixOffset(bounds.Min.X, bounds.Min.Y), src.Stride, width*4, height) {
			return ErrInvalid
		}
	case *image.NRGBA:
		if !validImagePixBuffer(src.Pix, src.PixOffset(bounds.Min.X, bounds.Min.Y), src.Stride, width*4, height) {
			return ErrInvalid
		}
	case *image.Gray:
		if !validImagePixBuffer(src.Pix, src.PixOffset(bounds.Min.X, bounds.Min.Y), src.Stride, width, height) {
			return ErrInvalid
		}
	case *image.YCbCr:
		if !validYCbCrImage(src, bounds) {
			return ErrInvalid
		}
	}
	quality := opts.Quality
	if quality <= 0 {
		quality = 75
	} else if quality > 100 {
		quality = 100
	}
	_, isGray := img.(*image.Gray)
	lumQ := buildJPEGQuantTable(&jpegStdLumQuant, quality)
	var chromQ jpegQuantTable
	if !isGray {
		chromQ = buildJPEGQuantTable(&jpegStdChromQuant, quality)
	}
	mcuW, mcuH := 16, 16
	if isGray {
		mcuW, mcuH = 8, 8
	}
	mcuCols := (width + mcuW - 1) / mcuW
	mcuRows := (height + mcuH - 1) / mcuH
	workers := opts.Workers
	if workers <= 0 {
		workers = min(8, runtime.GOMAXPROCS(0))
	}
	if workers > mcuRows {
		workers = mcuRows
	}
	numStripes := 1
	rowsPerStripe := mcuRows
	restartInterval := 0
	if workers > 1 {
		rowsPerStripe = (mcuRows + workers - 1) / workers
		maxRowsByDRI := 65535 / mcuCols
		if rowsPerStripe > maxRowsByDRI {
			rowsPerStripe = maxRowsByDRI
		}
		numStripes = (mcuRows + rowsPerStripe - 1) / rowsPerStripe
		if numStripes > 1 {
			restartInterval = rowsPerStripe * mcuCols
		} else {
			workers = 1
		}
	}
	if !opts.OptimizeCoding {
		if err := writeJPEGHeaders(w, width, height, isGray, opts.ExtraSegments, &lumQ, &chromQ, restartInterval,
			jpegStdDCLumSpec, jpegStdACLumSpec, jpegStdDCChromSpec, jpegStdACChromSpec); err != nil {
			return err
		}
		if numStripes == 1 {
			bw := acquireJPEGBitWriter(w)
			defer releaseJPEGBitWriter(bw)
			if err := encodeJPEGStripeDirect(ctx, bw, img, bounds, 0, mcuRows, mcuCols, isGray, &lumQ, &chromQ,
				&jpegStdDCLumLUT, &jpegStdACLumLUT, &jpegStdDCChromLUT, &jpegStdACChromLUT); err != nil {
				return err
			}
			bw.flushPadOnes()
			if err := bw.flushBuf(); err != nil {
				return err
			}
			_, err := w.Write([]byte{0xFF, 0xD9})
			return err
		}
		return writeJPEGStripesParallel(ctx, w, mcuRows, mcuCols, rowsPerStripe, numStripes, workers, 48,
			func(stripeCtx context.Context, bw *jpegBitWriter, _, r0, r1 int) error {
				return encodeJPEGStripeDirect(stripeCtx, bw, img, bounds, r0, r1, mcuCols, isGray, &lumQ, &chromQ,
					&jpegStdDCLumLUT, &jpegStdACLumLUT, &jpegStdDCChromLUT, &jpegStdACChromLUT)
			})
	}
	return encodeJPEGOptimized(ctx, w, img, bounds, width, height, mcuRows, mcuCols, rowsPerStripe, numStripes, restartInterval, workers, isGray,
		opts.ExtraSegments, &lumQ, &chromQ)
}

// buildJPEGQuantTable 按标准IJG质量曲线计算量化表及其无除法倒数查找表
// 入参: base Annex K.1基础量化表, quality 质量等级(1..100)
// 返回: jpegQuantTable 预计算量化表
func buildJPEGQuantTable(base *[64]uint8, quality int) jpegQuantTable {
	var scale int
	if quality < 50 {
		scale = 5000 / quality
	} else {
		scale = 200 - quality*2
	}
	var qt jpegQuantTable
	for k := range 64 {
		q := (int(base[jpegNaturalOrder[k]])*scale + 50) / 100
		if q < 1 {
			q = 1
		} else if q > 255 {
			q = 255
		}
		qt.zz[k] = uint8(q)
		q8 := uint64(q) * 8
		qt.half[k] = int32(q) * 4
		qt.recip[k] = ((uint64(1) << 32) + q8 - 1) / q8
	}
	return qt
}

// buildJPEGHuffLUT 由DHT规范构建256项单次查表Huffman编码查找表
// 入参: spec Huffman码长与符号规范
// 返回: jpegHuffLUT 编码查找表（低16位码字，高16位码长）
func buildJPEGHuffLUT(spec jpegHuffSpec) jpegHuffLUT {
	var lut jpegHuffLUT
	code := uint32(0)
	idx := 0
	for l := 1; l <= 16; l++ {
		cnt := int(spec.bits[l-1])
		for range cnt {
			sym := spec.vals[idx]
			lut[sym] = code | (uint32(l) << 16)
			code++
			idx++
		}
		code <<= 1
	}
	return lut
}

// buildOptimalJPEGHuffSpec 严格按ITU-T T.81 Annex K.2由符号频次构建最优16位限长且无全1码字的Huffman规范
// 入参: freq 符号频次切片
// 返回: jpegHuffSpec 最优DHT规范
func buildOptimalJPEGHuffSpec(freq []uint32) jpegHuffSpec {
	const dummySym = 256
	var f [257]uint64
	var codeSize [257]int
	var others [257]int
	for i := range others {
		others[i] = -1
	}
	active := 0
	for i, c := range freq {
		if c > 0 {
			f[i] = uint64(c)
			active++
		}
	}
	if active == 0 {
		return jpegHuffSpec{
			bits: [16]uint8{1},
			vals: []uint8{0},
		}
	}
	f[dummySym] = 1
	for {
		c1 := -1
		v1 := ^uint64(0)
		for i := range 257 {
			if f[i] > 0 && f[i] <= v1 {
				v1 = f[i]
				c1 = i
			}
		}
		c2 := -1
		v2 := ^uint64(0)
		for i := range 257 {
			if i != c1 && f[i] > 0 && f[i] <= v2 {
				v2 = f[i]
				c2 = i
			}
		}
		if c2 < 0 {
			break
		}
		f[c1] += f[c2]
		f[c2] = 0
		for {
			codeSize[c1]++
			if others[c1] < 0 {
				break
			}
			c1 = others[c1]
		}
		others[c1] = c2
		for {
			codeSize[c2]++
			if others[c2] < 0 {
				break
			}
			c2 = others[c2]
		}
	}
	var bitsCount [257]int
	for i := range 257 {
		if cs := codeSize[i]; cs > 0 {
			bitsCount[cs]++
		}
	}
	for i := 256; i > 16; i-- {
		for bitsCount[i] > 0 {
			j := i - 2
			for bitsCount[j] == 0 {
				j--
			}
			bitsCount[i] -= 2
			bitsCount[i-1]++
			bitsCount[j+1] += 2
			bitsCount[j]--
		}
	}
	i := 16
	for i > 0 && bitsCount[i] == 0 {
		i--
	}
	bitsCount[i]--
	var spec jpegHuffSpec
	totalVals := 0
	for l := 1; l <= 16; l++ {
		spec.bits[l-1] = uint8(bitsCount[l])
		totalVals += bitsCount[l]
	}
	spec.vals = make([]uint8, 0, totalVals)
	for l := 1; l <= 256; l++ {
		for sym := 0; sym < len(freq); sym++ {
			if codeSize[sym] == l {
				spec.vals = append(spec.vals, uint8(sym))
			}
		}
	}
	return spec
}

// writeJPEGHeaders 依次写出SOI、用户ExtraSegments、DQT、SOF0、可选DRI、DHT与SOS标准段头
// 入参: w 输出流, width/height 图像尺寸, isGray 灰度标记, extraSegments 附加标记段, lumQ/chromQ 量化表, ri 重启间隔, dcLum/acLum/dcChrom/acChrom 四组DHT规范
// 返回: error 写入错误
func writeJPEGHeaders(w io.Writer, width, height int, isGray bool, extraSegments [][]byte, lumQ, chromQ *jpegQuantTable, ri int,
	dcLum, acLum, dcChrom, acChrom jpegHuffSpec) error {
	var hdr bytes.Buffer
	hdr.Grow(768)
	hdr.Write([]byte{0xFF, 0xD8})
	for _, seg := range extraSegments {
		if len(seg) > 0 {
			hdr.Write(seg)
		}
	}
	if isGray {
		hdr.Write([]byte{0xFF, 0xDB, 0x00, 67, 0x00})
		hdr.Write(lumQ.zz[:])
		hdr.Write([]byte{
			0xFF, 0xC0, 0x00, 11, 8,
			byte(height >> 8), byte(height),
			byte(width >> 8), byte(width),
			1, 1, 0x11, 0,
		})
	} else {
		hdr.Write([]byte{0xFF, 0xDB, 0x00, 132, 0x00})
		hdr.Write(lumQ.zz[:])
		hdr.WriteByte(0x01)
		hdr.Write(chromQ.zz[:])
		hdr.Write([]byte{
			0xFF, 0xC0, 0x00, 17, 8,
			byte(height >> 8), byte(height),
			byte(width >> 8), byte(width),
			3,
			1, 0x22, 0,
			2, 0x11, 1,
			3, 0x11, 1,
		})
	}
	if ri > 0 {
		hdr.Write([]byte{0xFF, 0xDD, 0x00, 0x04, byte(ri >> 8), byte(ri)})
	}
	if isGray {
		dhtLen := 2 + (1 + 16 + len(dcLum.vals)) + (1 + 16 + len(acLum.vals))
		hdr.Write([]byte{0xFF, 0xC4, byte(dhtLen >> 8), byte(dhtLen)})
		hdr.WriteByte(0x00)
		hdr.Write(dcLum.bits[:])
		hdr.Write(dcLum.vals)
		hdr.WriteByte(0x10)
		hdr.Write(acLum.bits[:])
		hdr.Write(acLum.vals)
		hdr.Write([]byte{0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0x00, 0x3F, 0x00})
	} else {
		dhtLen := 2 + (1 + 16 + len(dcLum.vals)) + (1 + 16 + len(acLum.vals)) +
			(1 + 16 + len(dcChrom.vals)) + (1 + 16 + len(acChrom.vals))
		hdr.Write([]byte{0xFF, 0xC4, byte(dhtLen >> 8), byte(dhtLen)})
		hdr.WriteByte(0x00)
		hdr.Write(dcLum.bits[:])
		hdr.Write(dcLum.vals)
		hdr.WriteByte(0x10)
		hdr.Write(acLum.bits[:])
		hdr.Write(acLum.vals)
		hdr.WriteByte(0x01)
		hdr.Write(dcChrom.bits[:])
		hdr.Write(dcChrom.vals)
		hdr.WriteByte(0x11)
		hdr.Write(acChrom.bits[:])
		hdr.Write(acChrom.vals)
		hdr.Write([]byte{0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00})
	}
	_, err := w.Write(hdr.Bytes())
	return err
}

// acquireJPEGBitWriter 从对象池借用JPEG位流写入器并绑定目标流
// 入参: dst 目标输出流
// 返回: *jpegBitWriter 位流写入器
func acquireJPEGBitWriter(dst io.Writer) *jpegBitWriter {
	bw := jpegBitWriterPool.Get().(*jpegBitWriter)
	bw.dst = dst
	bw.acc = 0
	bw.nbits = 0
	bw.n = 0
	bw.err = nil
	return bw
}

// releaseJPEGBitWriter 归还JPEG位流写入器至对象池
// 入参: bw 位流写入器
func releaseJPEGBitWriter(bw *jpegBitWriter) {
	if bw == nil {
		return
	}
	bw.dst = nil
	bw.err = nil
	jpegBitWriterPool.Put(bw)
}

// flushBuf 将位写入器内部缓冲写出至底层io.Writer
// 返回: error 写入错误
func (bw *jpegBitWriter) flushBuf() error {
	if bw.err != nil {
		bw.n = 0
		return bw.err
	}
	if bw.n == 0 {
		return nil
	}
	_, bw.err = bw.dst.Write(bw.buf[:bw.n])
	bw.n = 0
	return bw.err
}

// putBits 以MSB-first顺序写入低n位比特并使用SWAR 0xFF探测高速执行字节填充
// 入参: bitsVal 待写入比特值, n 有效比特数(1..32)
func (bw *jpegBitWriter) putBits(bitsVal uint64, n uint) {
	bw.acc = (bw.acc << n) | bitsVal
	bw.nbits += n
	if bw.nbits >= 32 {
		bw.nbits -= 32
		w := uint32(bw.acc >> bw.nbits)
		nw := ^w
		if ((nw - 0x01010101) & w & 0x80808080) == 0 {
			binary.BigEndian.PutUint32(bw.buf[bw.n:], w)
			bw.n += 4
		} else {
			buf := bw.buf[:]
			pos := bw.n
			b0 := byte(w >> 24)
			buf[pos] = b0
			pos++
			if b0 == 0xFF {
				buf[pos] = 0
				pos++
			}
			b1 := byte(w >> 16)
			buf[pos] = b1
			pos++
			if b1 == 0xFF {
				buf[pos] = 0
				pos++
			}
			b2 := byte(w >> 8)
			buf[pos] = b2
			pos++
			if b2 == 0xFF {
				buf[pos] = 0
				pos++
			}
			b3 := byte(w)
			buf[pos] = b3
			pos++
			if b3 == 0xFF {
				buf[pos] = 0
				pos++
			}
			bw.n = pos
		}
		if bw.n >= 16384 {
			_ = bw.flushBuf()
		}
	}
}

// flushPadOnes 按ITU-T T.81规范用1比特补齐末字节并执行0xFF字节填充
func (bw *jpegBitWriter) flushPadOnes() {
	for bw.nbits >= 8 {
		bw.nbits -= 8
		b := byte(bw.acc >> bw.nbits)
		bw.buf[bw.n] = b
		bw.n++
		if b == 0xFF {
			bw.buf[bw.n] = 0
			bw.n++
		}
	}
	if bw.nbits > 0 {
		pad := 8 - bw.nbits
		b := byte((bw.acc << pad) | ((uint64(1) << pad) - 1))
		bw.buf[bw.n] = b
		bw.n++
		if b == 0xFF {
			bw.buf[bw.n] = 0
			bw.n++
		}
		bw.nbits = 0
		bw.acc = 0
	}
}

// jpegFDCTLLM 执行13位定点Loeffler-Ligtenberg-Moschytz快速8x8整数FDCT，输出精确放大8倍
// 入参: b 8x8电平平移像素块指针（就地变换）
func jpegFDCTLLM(b *[64]int32) {
	const (
		fix0298 = 2446
		fix0390 = 3196
		fix0541 = 4433
		fix0765 = 6270
		fix0899 = 7373
		fix1175 = 9633
		fix1501 = 12299
		fix1847 = 15137
		fix1961 = 16069
		fix2053 = 16819
		fix2562 = 20995
		fix3072 = 25172
	)
	for i := 0; i < 64; i += 8 {
		tmp0 := b[i+0] + b[i+7]
		tmp7 := b[i+0] - b[i+7]
		tmp1 := b[i+1] + b[i+6]
		tmp6 := b[i+1] - b[i+6]
		tmp2 := b[i+2] + b[i+5]
		tmp5 := b[i+2] - b[i+5]
		tmp3 := b[i+3] + b[i+4]
		tmp4 := b[i+3] - b[i+4]
		tmp10 := tmp0 + tmp3
		tmp13 := tmp0 - tmp3
		tmp11 := tmp1 + tmp2
		tmp12 := tmp1 - tmp2
		b[i+0] = (tmp10 + tmp11) << 2
		b[i+4] = (tmp10 - tmp11) << 2
		z1 := (tmp12 + tmp13) * fix0541
		b[i+2] = (z1 + tmp13*fix0765 + (1 << 10)) >> 11
		b[i+6] = (z1 - tmp12*fix1847 + (1 << 10)) >> 11
		z1 = tmp4 + tmp7
		z2 := tmp5 + tmp6
		z3 := tmp4 + tmp6
		z4 := tmp5 + tmp7
		z5 := (z3 + z4) * fix1175
		tmp4 *= fix0298
		tmp5 *= fix2053
		tmp6 *= fix3072
		tmp7 *= fix1501
		z1 *= -fix0899
		z2 *= -fix2562
		z3 *= -fix1961
		z4 *= -fix0390
		z3 += z5
		z4 += z5
		b[i+7] = (tmp4 + z1 + z3 + (1 << 10)) >> 11
		b[i+5] = (tmp5 + z2 + z4 + (1 << 10)) >> 11
		b[i+3] = (tmp6 + z2 + z3 + (1 << 10)) >> 11
		b[i+1] = (tmp7 + z1 + z4 + (1 << 10)) >> 11
	}
	for i := range 8 {
		tmp0 := b[i+0] + b[i+56]
		tmp7 := b[i+0] - b[i+56]
		tmp1 := b[i+8] + b[i+48]
		tmp6 := b[i+8] - b[i+48]
		tmp2 := b[i+16] + b[i+40]
		tmp5 := b[i+16] - b[i+40]
		tmp3 := b[i+24] + b[i+32]
		tmp4 := b[i+24] - b[i+32]
		tmp10 := tmp0 + tmp3
		tmp13 := tmp0 - tmp3
		tmp11 := tmp1 + tmp2
		tmp12 := tmp1 - tmp2
		b[i+0] = (tmp10 + tmp11 + 2) >> 2
		b[i+32] = (tmp10 - tmp11 + 2) >> 2
		z1 := (tmp12 + tmp13) * fix0541
		b[i+16] = (z1 + tmp13*fix0765 + (1 << 14)) >> 15
		b[i+48] = (z1 - tmp12*fix1847 + (1 << 14)) >> 15
		z1 = tmp4 + tmp7
		z2 := tmp5 + tmp6
		z3 := tmp4 + tmp6
		z4 := tmp5 + tmp7
		z5 := (z3 + z4) * fix1175
		tmp4 *= fix0298
		tmp5 *= fix2053
		tmp6 *= fix3072
		tmp7 *= fix1501
		z1 *= -fix0899
		z2 *= -fix2562
		z3 *= -fix1961
		z4 *= -fix0390
		z3 += z5
		z4 += z5
		b[i+56] = (tmp4 + z1 + z3 + (1 << 14)) >> 15
		b[i+40] = (tmp5 + z2 + z4 + (1 << 14)) >> 15
		b[i+24] = (tmp6 + z2 + z3 + (1 << 14)) >> 15
		b[i+8] = (tmp7 + z1 + z4 + (1 << 14)) >> 15
	}
}

// quantizeJPEGBlock 对LLM FDCT输出块执行无除法精确四舍五入量化并按ZigZag顺序输出
// 入参: raw FDCT输出块, qt 量化表, dst ZigZag量化系数输出切片(长度>=64)
func quantizeJPEGBlock(raw *[64]int32, qt *jpegQuantTable, dst []int16) {
	v0 := raw[0]
	s0 := v0 >> 31
	a0 := (v0 ^ s0) - s0
	q0 := int32((uint64(a0+qt.half[0]) * qt.recip[0]) >> 32)
	dc := (q0 ^ s0) - s0
	if dc > 1023 {
		dc = 1023
	} else if dc < -1024 {
		dc = -1024
	}
	dst[0] = int16(dc)
	for k := 1; k < 64; k++ {
		v := raw[jpegNaturalOrder[k]]
		s := v >> 31
		av := (v ^ s) - s
		half := qt.half[k]
		if av < half {
			dst[k] = 0
			continue
		}
		q := int32((uint64(av+half) * qt.recip[k]) >> 32)
		if q > 1023 {
			q = 1023
		}
		dst[k] = int16((q ^ s) - s)
	}
}

// writeJPEGBlockDirect 对单个8x8块融合FDCT、无除法量化与Huffman熵编码输出
// 入参: bw 位流写入器, raw 8x8像素块, qt 量化表, dcLUT/acLUT Huffman表, prevDC 上一DC值
// 返回: int32 更新后的DC值
func writeJPEGBlockDirect(bw *jpegBitWriter, raw *[64]int32, qt *jpegQuantTable, dcLUT, acLUT *jpegHuffLUT, prevDC int32) int32 {
	jpegFDCTLLM(raw)
	v0 := raw[0]
	s0 := v0 >> 31
	a0 := (v0 ^ s0) - s0
	q0 := int32((uint64(a0+qt.half[0]) * qt.recip[0]) >> 32)
	dc := (q0 ^ s0) - s0
	if dc > 1023 {
		dc = 1023
	} else if dc < -1024 {
		dc = -1024
	}
	diff := dc - prevDC
	if diff == 0 {
		p := dcLUT[0]
		bw.putBits(uint64(uint16(p)), uint(p>>16))
	} else {
		sign := diff >> 31
		ad := uint32((diff ^ sign) - sign)
		cat := uint(bits.Len32(ad))
		p := dcLUT[cat]
		bitsVal := uint64(diff+sign) & ((uint64(1) << cat) - 1)
		bw.putBits((uint64(uint16(p))<<cat)|bitsVal, uint(p>>16)+cat)
	}
	run := 0
	zrl := acLUT[0xF0]
	zrlCode, zrlLen := uint64(uint16(zrl)), uint(zrl>>16)
	for k := 1; k < 64; k++ {
		v := raw[jpegNaturalOrder[k]]
		s := v >> 31
		av := (v ^ s) - s
		half := qt.half[k]
		if av < half {
			run++
			continue
		}
		q := int32((uint64(av+half) * qt.recip[k]) >> 32)
		if q > 1023 {
			q = 1023
		}
		for run >= 16 {
			bw.putBits(zrlCode, zrlLen)
			run -= 16
		}
		cat := uint(bits.Len32(uint32(q)))
		sym := (run << 4) | int(cat)
		p := acLUT[sym]
		coeff := (q ^ s) - s
		bitsVal := uint64(coeff+s) & ((uint64(1) << cat) - 1)
		bw.putBits((uint64(uint16(p))<<cat)|bitsVal, uint(p>>16)+cat)
		run = 0
	}
	if run > 0 {
		eob := acLUT[0x00]
		bw.putBits(uint64(uint16(eob)), uint(eob>>16))
	}
	return dc
}

// countJPEGBlockFreq 统计已量化ZigZag系数块的DC与AC符号出现频次
// 入参: zz ZigZag系数切片(长度>=64), dcFreq DC频次表, acFreq AC频次表, prevDC 上一DC值
// 返回: int32 更新后的DC值
func countJPEGBlockFreq(zz []int16, dcFreq *[16]uint32, acFreq *[256]uint32, prevDC int32) int32 {
	dc := int32(zz[0])
	diff := dc - prevDC
	if diff == 0 {
		dcFreq[0]++
	} else {
		sign := diff >> 31
		dcFreq[bits.Len32(uint32((diff^sign)-sign))]++
	}
	run := 0
	for k := 1; k < 64; k++ {
		v := int32(zz[k])
		if v == 0 {
			run++
			continue
		}
		for run >= 16 {
			acFreq[0xF0]++
			run -= 16
		}
		sign := v >> 31
		cat := bits.Len32(uint32((v ^ sign) - sign))
		acFreq[(run<<4)|cat]++
		run = 0
	}
	if run > 0 {
		acFreq[0x00]++
	}
	return dc
}

// writeJPEGBlockQuantized 将已量化的ZigZag系数块按指定Huffman表编码写入位流
// 入参: bw 位流写入器, zz ZigZag系数切片(长度>=64), dcLUT/acLUT Huffman表, prevDC 上一DC值
// 返回: int32 更新后的DC值
func writeJPEGBlockQuantized(bw *jpegBitWriter, zz []int16, dcLUT, acLUT *jpegHuffLUT, prevDC int32) int32 {
	dc := int32(zz[0])
	diff := dc - prevDC
	if diff == 0 {
		p := dcLUT[0]
		bw.putBits(uint64(uint16(p)), uint(p>>16))
	} else {
		sign := diff >> 31
		ad := uint32((diff ^ sign) - sign)
		cat := uint(bits.Len32(ad))
		p := dcLUT[cat]
		bitsVal := uint64(diff+sign) & ((uint64(1) << cat) - 1)
		bw.putBits((uint64(uint16(p))<<cat)|bitsVal, uint(p>>16)+cat)
	}
	run := 0
	zrl := acLUT[0xF0]
	zrlCode, zrlLen := uint64(uint16(zrl)), uint(zrl>>16)
	for k := 1; k < 64; k++ {
		v := int32(zz[k])
		if v == 0 {
			run++
			continue
		}
		for run >= 16 {
			bw.putBits(zrlCode, zrlLen)
			run -= 16
		}
		sign := v >> 31
		ad := uint32((v ^ sign) - sign)
		cat := uint(bits.Len32(ad))
		p := acLUT[(run<<4)|int(cat)]
		bitsVal := uint64(v+sign) & ((uint64(1) << cat) - 1)
		bw.putBits((uint64(uint16(p))<<cat)|bitsVal, uint(p>>16)+cat)
		run = 0
	}
	if run > 0 {
		eob := acLUT[0x00]
		bw.putBits(uint64(uint16(eob)), uint(eob>>16))
	}
	return dc
}

// extractJPEGMCU420 从源图像提取16x16宏块的四个8x8亮度块与2x2下采样色度块（含边界像素复制）
// 入参: img 源图像, bounds 有效矩形, mx/my MCU左上角相对坐标, yBlocks 4个Y块, cb/cr 色度块
func extractJPEGMCU420(img image.Image, bounds image.Rectangle, mx, my int, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	w, h := bounds.Dx(), bounds.Dy()
	full := mx+16 <= w && my+16 <= h
	switch src := img.(type) {
	case *image.RGBA:
		extractRGBABytesMCU420(src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):], src.Stride, w, h, mx, my, full, yBlocks, cb, cr)
		return
	case *image.NRGBA:
		extractNRGBABytesMCU420(src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):], src.Stride, w, h, mx, my, full, yBlocks, cb, cr)
		return
	case *image.YCbCr:
		extractYCbCrMCU420(src, bounds, w, h, mx, my, full, yBlocks, cb, cr)
		return
	}
	for by := range 8 {
		py0 := bounds.Min.Y + min(my+by*2, h-1)
		py1 := bounds.Min.Y + min(my+by*2+1, h-1)
		ybRow := (by >> 2) * 2
		localY0 := (by & 3) * 16
		localY1 := localY0 + 8
		for bx := range 8 {
			px0 := bounds.Min.X + min(mx+bx*2, w-1)
			px1 := bounds.Min.X + min(mx+bx*2+1, w-1)
			r00, g00, b00, _ := img.At(px0, py0).RGBA()
			r10, g10, b10, _ := img.At(px1, py0).RGBA()
			r01, g01, b01, _ := img.At(px0, py1).RGBA()
			r11, g11, b11, _ := img.At(px1, py1).RGBA()
			R00, G00, B00 := r00>>8, g00>>8, b00>>8
			R10, G10, B10 := r10>>8, g10>>8, b10>>8
			R01, G01, B01 := r01>>8, g01>>8, b01>>8
			R11, G11, B11 := r11>>8, g11>>8, b11>>8
			bi := ybRow + (bx >> 2)
			lx := (bx & 3) * 2
			yBlocks[bi][localY0+lx] = (jpegYR[R00] + jpegYG[G00] + jpegYB[B00]) >> 16
			yBlocks[bi][localY0+lx+1] = (jpegYR[R10] + jpegYG[G10] + jpegYB[B10]) >> 16
			yBlocks[bi][localY1+lx] = (jpegYR[R01] + jpegYG[G01] + jpegYB[B01]) >> 16
			yBlocks[bi][localY1+lx+1] = (jpegYR[R11] + jpegYG[G11] + jpegYB[B11]) >> 16
			cbSum := jpegCbR[R00] + jpegCbG[G00] + jpegCbBCrR[B00] +
				jpegCbR[R10] + jpegCbG[G10] + jpegCbBCrR[B10] +
				jpegCbR[R01] + jpegCbG[G01] + jpegCbBCrR[B01] +
				jpegCbR[R11] + jpegCbG[G11] + jpegCbBCrR[B11]
			crSum := jpegCbBCrR[R00] + jpegCrG[G00] + jpegCrB[B00] +
				jpegCbBCrR[R10] + jpegCrG[G10] + jpegCrB[B10] +
				jpegCbBCrR[R01] + jpegCrG[G01] + jpegCrB[B01] +
				jpegCbBCrR[R11] + jpegCrG[G11] + jpegCrB[B11]
			cb[by*8+bx] = clampJPEGChroma((cbSum + (1 << 17)) >> 18)
			cr[by*8+bx] = clampJPEGChroma((crSum + (1 << 17)) >> 18)
		}
	}
}

// clampJPEGChroma 将电平平移后的色度分量夹紧至[-128,127]
// 入参: v 色度值
// 返回: int32 夹紧结果
func clampJPEGChroma(v int32) int32 {
	if v < -128 {
		return -128
	}
	if v > 127 {
		return 127
	}
	return v
}

// extractRGBABytesMCU420 使用8x256定点查表融合RGBA直读与2x2色度下采样提取16x16宏块
// 入参: pix 首像素起始切片, stride 行字节跨度, w/h 尺寸, mx/my 宏块坐标, full 是否完整在界内, yBlocks/cb/cr 输出块
func extractRGBABytesMCU420(pix []byte, stride, w, h, mx, my int, full bool, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	if full {
		baseX := mx * 4
		for by := range 8 {
			row0 := pix[(my+by*2)*stride+baseX : (my+by*2)*stride+baseX+64]
			row1 := pix[(my+by*2+1)*stride+baseX : (my+by*2+1)*stride+baseX+64]
			ybRow := (by >> 2) * 2
			localY0 := (by & 3) * 16
			localY1 := localY0 + 8
			cbOff := by * 8
			for bx := range 8 {
				o := bx * 8
				r00, g00, b00 := row0[o], row0[o+1], row0[o+2]
				r10, g10, b10 := row0[o+4], row0[o+5], row0[o+6]
				r01, g01, b01 := row1[o], row1[o+1], row1[o+2]
				r11, g11, b11 := row1[o+4], row1[o+5], row1[o+6]
				bi := ybRow + (bx >> 2)
				lx := (bx & 3) * 2
				yBlocks[bi][localY0+lx] = (jpegYR[r00] + jpegYG[g00] + jpegYB[b00]) >> 16
				yBlocks[bi][localY0+lx+1] = (jpegYR[r10] + jpegYG[g10] + jpegYB[b10]) >> 16
				yBlocks[bi][localY1+lx] = (jpegYR[r01] + jpegYG[g01] + jpegYB[b01]) >> 16
				yBlocks[bi][localY1+lx+1] = (jpegYR[r11] + jpegYG[g11] + jpegYB[b11]) >> 16
				cbSum := jpegCbR[r00] + jpegCbG[g00] + jpegCbBCrR[b00] +
					jpegCbR[r10] + jpegCbG[g10] + jpegCbBCrR[b10] +
					jpegCbR[r01] + jpegCbG[g01] + jpegCbBCrR[b01] +
					jpegCbR[r11] + jpegCbG[g11] + jpegCbBCrR[b11]
				crSum := jpegCbBCrR[r00] + jpegCrG[g00] + jpegCrB[b00] +
					jpegCbBCrR[r10] + jpegCrG[g10] + jpegCrB[b10] +
					jpegCbBCrR[r01] + jpegCrG[g01] + jpegCrB[b01] +
					jpegCbBCrR[r11] + jpegCrG[g11] + jpegCrB[b11]
				cb[cbOff+bx] = clampJPEGChroma((cbSum + (1 << 17)) >> 18)
				cr[cbOff+bx] = clampJPEGChroma((crSum + (1 << 17)) >> 18)
			}
		}
		return
	}
	wMax, hMax := w-1, h-1
	for by := range 8 {
		row0 := pix[min(my+by*2, hMax)*stride:]
		row1 := pix[min(my+by*2+1, hMax)*stride:]
		ybRow := (by >> 2) * 2
		localY0 := (by & 3) * 16
		localY1 := localY0 + 8
		cbOff := by * 8
		for bx := range 8 {
			o0 := min(mx+bx*2, wMax) * 4
			o1 := min(mx+bx*2+1, wMax) * 4
			r00, g00, b00 := row0[o0], row0[o0+1], row0[o0+2]
			r10, g10, b10 := row0[o1], row0[o1+1], row0[o1+2]
			r01, g01, b01 := row1[o0], row1[o0+1], row1[o0+2]
			r11, g11, b11 := row1[o1], row1[o1+1], row1[o1+2]
			bi := ybRow + (bx >> 2)
			lx := (bx & 3) * 2
			yBlocks[bi][localY0+lx] = (jpegYR[r00] + jpegYG[g00] + jpegYB[b00]) >> 16
			yBlocks[bi][localY0+lx+1] = (jpegYR[r10] + jpegYG[g10] + jpegYB[b10]) >> 16
			yBlocks[bi][localY1+lx] = (jpegYR[r01] + jpegYG[g01] + jpegYB[b01]) >> 16
			yBlocks[bi][localY1+lx+1] = (jpegYR[r11] + jpegYG[g11] + jpegYB[b11]) >> 16
			cbSum := jpegCbR[r00] + jpegCbG[g00] + jpegCbBCrR[b00] +
				jpegCbR[r10] + jpegCbG[g10] + jpegCbBCrR[b10] +
				jpegCbR[r01] + jpegCbG[g01] + jpegCbBCrR[b01] +
				jpegCbR[r11] + jpegCbG[g11] + jpegCbBCrR[b11]
			crSum := jpegCbBCrR[r00] + jpegCrG[g00] + jpegCrB[b00] +
				jpegCbBCrR[r10] + jpegCrG[g10] + jpegCrB[b10] +
				jpegCbBCrR[r01] + jpegCrG[g01] + jpegCrB[b01] +
				jpegCbBCrR[r11] + jpegCrG[g11] + jpegCrB[b11]
			cb[cbOff+bx] = clampJPEGChroma((cbSum + (1 << 17)) >> 18)
			cr[cbOff+bx] = clampJPEGChroma((crSum + (1 << 17)) >> 18)
		}
	}
}

// premulNRGBAPixel 将非预乘NRGBA像素按标准color.NRGBA.RGBA()语义预乘为8位RGB
// 入参: r/g/b/a 非预乘通道字节
// 返回: byte/byte/byte 预乘后RGB字节
func premulNRGBAPixel(r, g, b, a byte) (byte, byte, byte) {
	if a == 255 {
		return r, g, b
	}
	if a == 0 {
		return 0, 0, 0
	}
	a32 := uint32(a)
	return byte(((uint32(r) * 257 * a32) / 255) >> 8),
		byte(((uint32(g) * 257 * a32) / 255) >> 8),
		byte(((uint32(b) * 257 * a32) / 255) >> 8)
}

// extractNRGBABytesMCU420 按标准预乘语义提取*image.NRGBA的16x16宏块亮度与2x2色度块
// 入参: pix 首像素起始切片, stride 行字节跨度, w/h 尺寸, mx/my 宏块坐标, full 是否完整在界内, yBlocks/cb/cr 输出块
func extractNRGBABytesMCU420(pix []byte, stride, w, h, mx, my int, full bool, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	if full {
		baseX := mx * 4
		for by := range 8 {
			row0 := pix[(my+by*2)*stride+baseX : (my+by*2)*stride+baseX+64]
			row1 := pix[(my+by*2+1)*stride+baseX : (my+by*2+1)*stride+baseX+64]
			ybRow := (by >> 2) * 2
			localY0 := (by & 3) * 16
			localY1 := localY0 + 8
			cbOff := by * 8
			for bx := range 8 {
				o := bx * 8
				r00, g00, b00 := premulNRGBAPixel(row0[o], row0[o+1], row0[o+2], row0[o+3])
				r10, g10, b10 := premulNRGBAPixel(row0[o+4], row0[o+5], row0[o+6], row0[o+7])
				r01, g01, b01 := premulNRGBAPixel(row1[o], row1[o+1], row1[o+2], row1[o+3])
				r11, g11, b11 := premulNRGBAPixel(row1[o+4], row1[o+5], row1[o+6], row1[o+7])
				bi := ybRow + (bx >> 2)
				lx := (bx & 3) * 2
				yBlocks[bi][localY0+lx] = (jpegYR[r00] + jpegYG[g00] + jpegYB[b00]) >> 16
				yBlocks[bi][localY0+lx+1] = (jpegYR[r10] + jpegYG[g10] + jpegYB[b10]) >> 16
				yBlocks[bi][localY1+lx] = (jpegYR[r01] + jpegYG[g01] + jpegYB[b01]) >> 16
				yBlocks[bi][localY1+lx+1] = (jpegYR[r11] + jpegYG[g11] + jpegYB[b11]) >> 16
				cbSum := jpegCbR[r00] + jpegCbG[g00] + jpegCbBCrR[b00] +
					jpegCbR[r10] + jpegCbG[g10] + jpegCbBCrR[b10] +
					jpegCbR[r01] + jpegCbG[g01] + jpegCbBCrR[b01] +
					jpegCbR[r11] + jpegCbG[g11] + jpegCbBCrR[b11]
				crSum := jpegCbBCrR[r00] + jpegCrG[g00] + jpegCrB[b00] +
					jpegCbBCrR[r10] + jpegCrG[g10] + jpegCrB[b10] +
					jpegCbBCrR[r01] + jpegCrG[g01] + jpegCrB[b01] +
					jpegCbBCrR[r11] + jpegCrG[g11] + jpegCrB[b11]
				cb[cbOff+bx] = clampJPEGChroma((cbSum + (1 << 17)) >> 18)
				cr[cbOff+bx] = clampJPEGChroma((crSum + (1 << 17)) >> 18)
			}
		}
		return
	}
	wMax, hMax := w-1, h-1
	for by := range 8 {
		row0 := pix[min(my+by*2, hMax)*stride:]
		row1 := pix[min(my+by*2+1, hMax)*stride:]
		ybRow := (by >> 2) * 2
		localY0 := (by & 3) * 16
		localY1 := localY0 + 8
		cbOff := by * 8
		for bx := range 8 {
			o0 := min(mx+bx*2, wMax) * 4
			o1 := min(mx+bx*2+1, wMax) * 4
			r00, g00, b00 := premulNRGBAPixel(row0[o0], row0[o0+1], row0[o0+2], row0[o0+3])
			r10, g10, b10 := premulNRGBAPixel(row0[o1], row0[o1+1], row0[o1+2], row0[o1+3])
			r01, g01, b01 := premulNRGBAPixel(row1[o0], row1[o0+1], row1[o0+2], row1[o0+3])
			r11, g11, b11 := premulNRGBAPixel(row1[o1], row1[o1+1], row1[o1+2], row1[o1+3])
			bi := ybRow + (bx >> 2)
			lx := (bx & 3) * 2
			yBlocks[bi][localY0+lx] = (jpegYR[r00] + jpegYG[g00] + jpegYB[b00]) >> 16
			yBlocks[bi][localY0+lx+1] = (jpegYR[r10] + jpegYG[g10] + jpegYB[b10]) >> 16
			yBlocks[bi][localY1+lx] = (jpegYR[r01] + jpegYG[g01] + jpegYB[b01]) >> 16
			yBlocks[bi][localY1+lx+1] = (jpegYR[r11] + jpegYG[g11] + jpegYB[b11]) >> 16
			cbSum := jpegCbR[r00] + jpegCbG[g00] + jpegCbBCrR[b00] +
				jpegCbR[r10] + jpegCbG[g10] + jpegCbBCrR[b10] +
				jpegCbR[r01] + jpegCbG[g01] + jpegCbBCrR[b01] +
				jpegCbR[r11] + jpegCbG[g11] + jpegCbBCrR[b11]
			crSum := jpegCbBCrR[r00] + jpegCrG[g00] + jpegCrB[b00] +
				jpegCbBCrR[r10] + jpegCrG[g10] + jpegCrB[b10] +
				jpegCbBCrR[r01] + jpegCrG[g01] + jpegCrB[b01] +
				jpegCbBCrR[r11] + jpegCrG[g11] + jpegCrB[b11]
			cb[cbOff+bx] = clampJPEGChroma((cbSum + (1 << 17)) >> 18)
			cr[cbOff+bx] = clampJPEGChroma((crSum + (1 << 17)) >> 18)
		}
	}
}

// extractYCbCrMCU420 从*image.YCbCr直接提取16x16宏块，避免往返RGB色彩转换的精度损失
// 入参: src YCbCr源图, bounds 有效矩形, w/h 尺寸, mx/my 宏块坐标, full 是否完整在界内, yBlocks/cb/cr 输出块
func extractYCbCrMCU420(src *image.YCbCr, bounds image.Rectangle, w, h, mx, my int, full bool, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	if full && src.SubsampleRatio == image.YCbCrSubsampleRatio420 && (bounds.Min.X&1) == 0 && (bounds.Min.Y&1) == 0 {
		yBase := src.YOffset(bounds.Min.X+mx, bounds.Min.Y+my)
		for row := range 16 {
			yRow := src.Y[yBase+row*src.YStride : yBase+row*src.YStride+16]
			bi0 := (row >> 3) * 2
			lo := (row & 7) * 8
			for col := range 8 {
				yBlocks[bi0][lo+col] = int32(yRow[col]) - 128
				yBlocks[bi0+1][lo+col] = int32(yRow[col+8]) - 128
			}
		}
		cBase := src.COffset(bounds.Min.X+mx, bounds.Min.Y+my)
		for row := range 8 {
			cbRow := src.Cb[cBase+row*src.CStride : cBase+row*src.CStride+8]
			crRow := src.Cr[cBase+row*src.CStride : cBase+row*src.CStride+8]
			co := row * 8
			for col := range 8 {
				cb[co+col] = int32(cbRow[col]) - 128
				cr[co+col] = int32(crRow[col]) - 128
			}
		}
		return
	}
	wMax, hMax := w-1, h-1
	for by := range 8 {
		py0 := bounds.Min.Y + min(my+by*2, hMax)
		py1 := bounds.Min.Y + min(my+by*2+1, hMax)
		ybRow := (by >> 2) * 2
		localY0 := (by & 3) * 16
		localY1 := localY0 + 8
		cbOff := by * 8
		for bx := range 8 {
			px0 := bounds.Min.X + min(mx+bx*2, wMax)
			px1 := bounds.Min.X + min(mx+bx*2+1, wMax)
			bi := ybRow + (bx >> 2)
			lx := (bx & 3) * 2
			yBlocks[bi][localY0+lx] = int32(src.Y[src.YOffset(px0, py0)]) - 128
			yBlocks[bi][localY0+lx+1] = int32(src.Y[src.YOffset(px1, py0)]) - 128
			yBlocks[bi][localY1+lx] = int32(src.Y[src.YOffset(px0, py1)]) - 128
			yBlocks[bi][localY1+lx+1] = int32(src.Y[src.YOffset(px1, py1)]) - 128
			c00 := src.COffset(px0, py0)
			c10 := src.COffset(px1, py0)
			c01 := src.COffset(px0, py1)
			c11 := src.COffset(px1, py1)
			cbAvg := (int32(src.Cb[c00]) + int32(src.Cb[c10]) + int32(src.Cb[c01]) + int32(src.Cb[c11]) + 2) >> 2
			crAvg := (int32(src.Cr[c00]) + int32(src.Cr[c10]) + int32(src.Cr[c01]) + int32(src.Cr[c11]) + 2) >> 2
			cb[cbOff+bx] = cbAvg - 128
			cr[cbOff+bx] = crAvg - 128
		}
	}
}

// extractGrayBlock8x8 从*image.Gray直读8x8亮度块并执行边缘像素复制与电平平移
// 入参: src 灰度源图, bounds 有效矩形, mx/my 块坐标, dst 输出8x8块
func extractGrayBlock8x8(src *image.Gray, bounds image.Rectangle, mx, my int, dst *[64]int32) {
	w, h := bounds.Dx(), bounds.Dy()
	pix := src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):]
	stride := src.Stride
	if mx+8 <= w && my+8 <= h {
		for row := range 8 {
			sRow := pix[(my+row)*stride+mx : (my+row)*stride+mx+8]
			do := row * 8
			dst[do+0] = int32(sRow[0]) - 128
			dst[do+1] = int32(sRow[1]) - 128
			dst[do+2] = int32(sRow[2]) - 128
			dst[do+3] = int32(sRow[3]) - 128
			dst[do+4] = int32(sRow[4]) - 128
			dst[do+5] = int32(sRow[5]) - 128
			dst[do+6] = int32(sRow[6]) - 128
			dst[do+7] = int32(sRow[7]) - 128
		}
		return
	}
	wMax, hMax := w-1, h-1
	for row := range 8 {
		sRow := pix[min(my+row, hMax)*stride:]
		do := row * 8
		for col := range 8 {
			dst[do+col] = int32(sRow[min(mx+col, wMax)]) - 128
		}
	}
}

// encodeJPEGStripeDirect 将指定MCU行区间直接执行FDCT、量化与Huffman编码写入位流
// 入参: ctx 取消Context, bw 位流写入器, img 源图像, bounds 有效矩形, startRow/endRow MCU行范围, mcuCols 每行MCU数, isGray 灰度标记, lumQ/chromQ 量化表, dcLum/acLum/dcChrom/acChrom Huffman表
// 返回: error 编码、写入或取消错误
func encodeJPEGStripeDirect(ctx context.Context, bw *jpegBitWriter, img image.Image, bounds image.Rectangle, startRow, endRow, mcuCols int, isGray bool,
	lumQ, chromQ *jpegQuantTable, dcLum, acLum, dcChrom, acChrom *jpegHuffLUT) error {
	if isGray {
		gray := img.(*image.Gray)
		var blk [64]int32
		var prevY int32
		for mr := startRow; mr < endRow; mr++ {
			if (mr-startRow)&15 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			my := mr * 8
			for mc := range mcuCols {
				extractGrayBlock8x8(gray, bounds, mc*8, my, &blk)
				prevY = writeJPEGBlockDirect(bw, &blk, lumQ, dcLum, acLum, prevY)
				if bw.err != nil {
					return bw.err
				}
			}
		}
		return bw.err
	}
	var yBlocks [4][64]int32
	var cb, cr [64]int32
	var prevY, prevCb, prevCr int32
	for mr := startRow; mr < endRow; mr++ {
		if (mr-startRow)&7 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		my := mr * 16
		for mc := range mcuCols {
			extractJPEGMCU420(img, bounds, mc*16, my, &yBlocks, &cb, &cr)
			prevY = writeJPEGBlockDirect(bw, &yBlocks[0], lumQ, dcLum, acLum, prevY)
			prevY = writeJPEGBlockDirect(bw, &yBlocks[1], lumQ, dcLum, acLum, prevY)
			prevY = writeJPEGBlockDirect(bw, &yBlocks[2], lumQ, dcLum, acLum, prevY)
			prevY = writeJPEGBlockDirect(bw, &yBlocks[3], lumQ, dcLum, acLum, prevY)
			prevCb = writeJPEGBlockDirect(bw, &cb, chromQ, dcChrom, acChrom, prevCb)
			prevCr = writeJPEGBlockDirect(bw, &cr, chromQ, dcChrom, acChrom, prevCr)
			if bw.err != nil {
				return bw.err
			}
		}
	}
	return bw.err
}

// writeJPEGStripesParallel 使用标准DRI/RST0..7重启间隔并发执行条带编码并按序流式写出至EOI
// 入参: ctx 取消Context, w 目标输出流, mcuRows/mcuCols/rowsPerStripe/numStripes/workers 网格与并发参数, estPerMCU 预估单MCU字节数, emit 单条带编码回调
// 返回: error 编码、写入或取消错误
func writeJPEGStripesParallel(ctx context.Context, w io.Writer, mcuRows, mcuCols, rowsPerStripe, numStripes, workers, estPerMCU int,
	emit func(stripeCtx context.Context, bw *jpegBitWriter, si, r0, r1 int) error) error {
	type stripeOut struct {
		data []byte
		err  error
	}
	stripeCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	results := make([]chan stripeOut, numStripes)
	for i := range numStripes {
		results[i] = make(chan stripeOut, 1)
	}
	jobs := make(chan int, numStripes)
	for i := range numStripes {
		jobs <- i
	}
	close(jobs)
	nWorkers := min(workers, numStripes)
	for range nWorkers {
		go func() {
			for si := range jobs {
				r0 := si * rowsPerStripe
				r1 := min(r0+rowsPerStripe, mcuRows)
				var buf bytes.Buffer
				if est := (r1 - r0) * mcuCols * estPerMCU; est > 0 {
					buf.Grow(est)
				}
				bw := acquireJPEGBitWriter(&buf)
				err := emit(stripeCtx, bw, si, r0, r1)
				if err == nil {
					bw.flushPadOnes()
					err = bw.flushBuf()
				}
				releaseJPEGBitWriter(bw)
				if err == nil && si < numStripes-1 {
					buf.Write([]byte{0xFF, byte(0xD0 + (si & 7))})
				}
				results[si] <- stripeOut{data: buf.Bytes(), err: err}
			}
		}()
	}
	var firstErr error
	for si := range numStripes {
		res := <-results[si]
		if firstErr != nil {
			continue
		}
		if res.err != nil {
			firstErr = res.err
			cancel()
			continue
		}
		if _, err := w.Write(res.data); err != nil {
			firstErr = err
			cancel()
		}
	}
	if firstErr != nil {
		return firstErr
	}
	_, err := w.Write([]byte{0xFF, 0xD9})
	return err
}

// encodeJPEGOptimized 执行单遍FDCT量化与频次统计、最优Huffman表构建及熵编码输出
// 入参: ctx 取消Context, w 目标输出流, img 源图像, bounds 矩形, width/height/mcuRows/mcuCols/rowsPerStripe/numStripes/restartInterval/workers 图像与并行网格参数, isGray 灰度标记, extraSegments 附加段, lumQ/chromQ 量化表
// 返回: error 编码、写入或取消错误
func encodeJPEGOptimized(ctx context.Context, w io.Writer, img image.Image, bounds image.Rectangle,
	width, height, mcuRows, mcuCols, rowsPerStripe, numStripes, restartInterval, workers int, isGray bool,
	extraSegments [][]byte, lumQ, chromQ *jpegQuantTable) error {
	blocksPerMCU := 6
	if isGray {
		blocksPerMCU = 1
	}
	totalMCUs := mcuRows * mcuCols
	coeffs := make([]int16, totalMCUs*blocksPerMCU*64)
	stripeFreqs := make([]jpegStripeFreq, numStripes)
	quantizeStripe := func(runCtx context.Context, si int) error {
		r0 := si * rowsPerStripe
		r1 := min(r0+rowsPerStripe, mcuRows)
		sf := &stripeFreqs[si]
		if isGray {
			gray := img.(*image.Gray)
			var blk [64]int32
			var prevY int32
			for mr := r0; mr < r1; mr++ {
				if (mr-r0)&15 == 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				my := mr * 8
				rowBase := mr * mcuCols * 64
				for mc := range mcuCols {
					extractGrayBlock8x8(gray, bounds, mc*8, my, &blk)
					jpegFDCTLLM(&blk)
					zz := coeffs[rowBase+mc*64 : rowBase+(mc+1)*64]
					quantizeJPEGBlock(&blk, lumQ, zz)
					prevY = countJPEGBlockFreq(zz, &sf.dcLum, &sf.acLum, prevY)
				}
			}
			return nil
		}
		var yBlocks [4][64]int32
		var cb, cr [64]int32
		var prevY, prevCb, prevCr int32
		for mr := r0; mr < r1; mr++ {
			if (mr-r0)&7 == 0 {
				if err := runCtx.Err(); err != nil {
					return err
				}
			}
			my := mr * 16
			rowBase := mr * mcuCols * 384
			for mc := range mcuCols {
				extractJPEGMCU420(img, bounds, mc*16, my, &yBlocks, &cb, &cr)
				base := rowBase + mc*384
				for bi := range 4 {
					jpegFDCTLLM(&yBlocks[bi])
					zz := coeffs[base+bi*64 : base+(bi+1)*64]
					quantizeJPEGBlock(&yBlocks[bi], lumQ, zz)
					prevY = countJPEGBlockFreq(zz, &sf.dcLum, &sf.acLum, prevY)
				}
				jpegFDCTLLM(&cb)
				zzCb := coeffs[base+256 : base+320]
				quantizeJPEGBlock(&cb, chromQ, zzCb)
				prevCb = countJPEGBlockFreq(zzCb, &sf.dcChrom, &sf.acChrom, prevCb)
				jpegFDCTLLM(&cr)
				zzCr := coeffs[base+320 : base+384]
				quantizeJPEGBlock(&cr, chromQ, zzCr)
				prevCr = countJPEGBlockFreq(zzCr, &sf.dcChrom, &sf.acChrom, prevCr)
			}
		}
		return nil
	}
	if numStripes == 1 {
		if err := quantizeStripe(ctx, 0); err != nil {
			return err
		}
	} else {
		stripeCtx, cancel := context.WithCancel(ctx)
		defer cancel()
		jobs := make(chan int, numStripes)
		for si := range numStripes {
			jobs <- si
		}
		close(jobs)
		var wg sync.WaitGroup
		var errMu sync.Mutex
		var firstErr error
		nWorkers := min(workers, numStripes)
		wg.Add(nWorkers)
		for range nWorkers {
			go func() {
				defer wg.Done()
				for si := range jobs {
					if err := quantizeStripe(stripeCtx, si); err != nil {
						errMu.Lock()
						if firstErr == nil {
							firstErr = err
							cancel()
						}
						errMu.Unlock()
						return
					}
				}
			}()
		}
		wg.Wait()
		if firstErr != nil {
			return firstErr
		}
	}
	var totalFreq jpegStripeFreq
	for si := range numStripes {
		sf := &stripeFreqs[si]
		for i := range 16 {
			totalFreq.dcLum[i] += sf.dcLum[i]
			totalFreq.dcChrom[i] += sf.dcChrom[i]
		}
		for i := range 256 {
			totalFreq.acLum[i] += sf.acLum[i]
			totalFreq.acChrom[i] += sf.acChrom[i]
		}
	}
	dcLumSpec := buildOptimalJPEGHuffSpec(totalFreq.dcLum[:])
	acLumSpec := buildOptimalJPEGHuffSpec(totalFreq.acLum[:])
	dcLumLUT := buildJPEGHuffLUT(dcLumSpec)
	acLumLUT := buildJPEGHuffLUT(acLumSpec)
	var dcChromSpec, acChromSpec jpegHuffSpec
	var dcChromLUT, acChromLUT jpegHuffLUT
	if !isGray {
		dcChromSpec = buildOptimalJPEGHuffSpec(totalFreq.dcChrom[:])
		acChromSpec = buildOptimalJPEGHuffSpec(totalFreq.acChrom[:])
		dcChromLUT = buildJPEGHuffLUT(dcChromSpec)
		acChromLUT = buildJPEGHuffLUT(acChromSpec)
	}
	if err := writeJPEGHeaders(w, width, height, isGray, extraSegments, lumQ, chromQ, restartInterval,
		dcLumSpec, acLumSpec, dcChromSpec, acChromSpec); err != nil {
		return err
	}
	emitQuantizedStripe := func(runCtx context.Context, bw *jpegBitWriter, si int) error {
		r0 := si * rowsPerStripe
		r1 := min(r0+rowsPerStripe, mcuRows)
		if isGray {
			var prevY int32
			for mr := r0; mr < r1; mr++ {
				if (mr-r0)&31 == 0 {
					if err := runCtx.Err(); err != nil {
						return err
					}
				}
				rowBase := mr * mcuCols * 64
				for mc := range mcuCols {
					prevY = writeJPEGBlockQuantized(bw, coeffs[rowBase+mc*64:rowBase+(mc+1)*64], &dcLumLUT, &acLumLUT, prevY)
					if bw.err != nil {
						return bw.err
					}
				}
			}
			return bw.err
		}
		var prevY, prevCb, prevCr int32
		for mr := r0; mr < r1; mr++ {
			if (mr-r0)&15 == 0 {
				if err := runCtx.Err(); err != nil {
					return err
				}
			}
			rowBase := mr * mcuCols * 384
			for mc := range mcuCols {
				base := rowBase + mc*384
				prevY = writeJPEGBlockQuantized(bw, coeffs[base:base+64], &dcLumLUT, &acLumLUT, prevY)
				prevY = writeJPEGBlockQuantized(bw, coeffs[base+64:base+128], &dcLumLUT, &acLumLUT, prevY)
				prevY = writeJPEGBlockQuantized(bw, coeffs[base+128:base+192], &dcLumLUT, &acLumLUT, prevY)
				prevY = writeJPEGBlockQuantized(bw, coeffs[base+192:base+256], &dcLumLUT, &acLumLUT, prevY)
				prevCb = writeJPEGBlockQuantized(bw, coeffs[base+256:base+320], &dcChromLUT, &acChromLUT, prevCb)
				prevCr = writeJPEGBlockQuantized(bw, coeffs[base+320:base+384], &dcChromLUT, &acChromLUT, prevCr)
				if bw.err != nil {
					return bw.err
				}
			}
		}
		return bw.err
	}
	if numStripes == 1 {
		bw := acquireJPEGBitWriter(w)
		defer releaseJPEGBitWriter(bw)
		if err := emitQuantizedStripe(ctx, bw, 0); err != nil {
			return err
		}
		bw.flushPadOnes()
		if err := bw.flushBuf(); err != nil {
			return err
		}
		_, err := w.Write([]byte{0xFF, 0xD9})
		return err
	}
	return writeJPEGStripesParallel(ctx, w, mcuRows, mcuCols, rowsPerStripe, numStripes, workers, 40,
		func(stripeCtx context.Context, bw *jpegBitWriter, si, _, _ int) error {
			return emitQuantizedStripe(stripeCtx, bw, si)
		})
}
