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
	"sync/atomic"
)

// JPEG对象池容量上限常量
const (
	jpegMaxPooledCoeffLen   = 4 << 20
	jpegMaxPooledCoeffBytes = 16 << 20
	jpegMaxPooledStripeCap  = 2 << 20
)

// ITU-T T.81标准ZigZag映射、IJG量化表、Annex K.3标准Huffman规范、色域查找表与对象池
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
	jpegZigZagPos   [64]uint8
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
	jpegStdHuff4      [1024]uint32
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
	jpegCoeffTierLens = [7]int{
		64 << 10,
		128 << 10,
		256 << 10,
		512 << 10,
		1 << 20,
		2 << 20,
		4 << 20,
	}
	jpegCoeffTierCaps = [7]int{4, 4, 4, 2, 2, 2, 1}
	jpegCoeffPool     jpegCoeffBucketPool
	jpegStripeBufPool = sync.Pool{
		New: func() any {
			return &bytes.Buffer{}
		},
	}
)

// JPEGEncodeOptions 定义严格遵循ITU-T T.81标准的JPEG编码参数
// Quality非正时默认75（范围1..100），Workers非正时按核数自动并行，OptimizeCoding启用二遍最优Huffman表，ExtraSegments紧跟SOI原样写入，Background非nil时在行读取阶段单遍融合背景色
type JPEGEncodeOptions struct {
	Quality        int
	Workers        int
	OptimizeCoding bool
	ExtraSegments  [][]byte
	Background     *Color
}

// jpegBgSpec 保存预解包后的可选单遍融合背景色参数
type jpegBgSpec struct {
	enabled bool
	white   bool
	r, g, b uint32
}

// jpegHuffSpec 描述DHT段所需的各码长符号计数与符号序列
type jpegHuffSpec struct {
	bits [16]uint8
	vals []uint8
}

// jpegHuffLUT 将每个8位Huffman符号打包为码字与码长以支持单次查表输出
type jpegHuffLUT [256]uint32

// jpegQuantTable 预存ZigZag与自然序量化值、半步长及无除法倒数以消除硬件除法并支持AVX2顺序量化
type jpegQuantTable struct {
	zz       [64]uint8
	half     [64]int32
	recip    [64]uint64
	natHalf  [64]int32
	natRecip [64]uint32
}

// jpegBitWriter 实现MSB-first 64位累加器与64-bit SWAR 0xFF字节填充的JPEG熵流写入器
type jpegBitWriter struct {
	dst   io.Writer
	acc   uint64
	nbits uint
	n     int
	buf   [16384 + 512]byte
	err   error
}

// jpegStripeFreq 保存单个条带统计的四张Huffman符号频次表
type jpegStripeFreq struct {
	dcLum   [16]uint32
	acLum   [256]uint32
	dcChrom [16]uint32
	acChrom [256]uint32
}

// jpegCoeffBuf 封装可池化复用的紧凑RLE熵编码Token切片与分档索引
type jpegCoeffBuf struct {
	data []uint32
	tier int
}

// jpegCoeffBucket 保存单个Token缓冲尺寸档位的有界复用栈
type jpegCoeffBucket struct {
	mu      sync.Mutex
	entries []*jpegCoeffBuf
}

// jpegCoeffBucketPool 按尺寸分档与总字节上限管理Token缓冲，满载时溢流至sync.Pool减少高峰堆分配
type jpegCoeffBucketPool struct {
	buckets    [7]jpegCoeffBucket
	overflow   [7]sync.Pool
	totalBytes atomic.Int64
}

// jpegStreamColorMCU 保存并行流式彩色4:2:0宏块的量化DC与各块AC Token长度
type jpegStreamColorMCU struct {
	dc    [6]int16
	acLen [6]uint8
	flags uint8
	_     uint8
}

// jpegStreamGrayBlock 保存并行流式灰度8x8块的量化DC与AC Token长度
type jpegStreamGrayBlock struct {
	dc    int16
	acLen uint8
	_     uint8
}

// jpegStreamWorkerState 保存单个流式并行编码Worker的复用缓冲区与局部AC频次表
type jpegStreamWorkerState struct {
	colorMCUs  []jpegStreamColorMCU
	grayBlocks []jpegStreamGrayBlock
	acTokens   []uint32
	acLum      [256]uint32
	acChrom    [256]uint32
	err        error
}

// JPEGStreamEncoder 支持按行或按水平条带流式编码标准ITU-T T.81基线JPEG，无需驻留整页像素缓冲
type JPEGStreamEncoder struct {
	dst         io.Writer
	width       int
	height      int
	opts        JPEGEncodeOptions
	bg          jpegBgSpec
	quality     int
	workers     int
	lumQ        jpegQuantTable
	chromQ      jpegQuantTable
	isGray      bool
	headerDone  bool
	mcuW        int
	mcuH        int
	mcuCols     int
	mcuRows     int
	writtenY    int
	mcuRowIdx   int
	bw          *jpegBitWriter
	prevY       int32
	prevCb      int32
	prevCr      int32
	remPix      []byte
	remRows     int
	remPremul   bool
	remGrayRGBA bool
	coeffBuf    *jpegCoeffBuf
	tokens      []uint32
	optFreq     jpegStripeFreq
	parBufs     []jpegStreamWorkerState
	closed      bool
	err         error
}

// init 预建ZigZag逆映射、8x256色域转换查表与ITU-T T.81标准Huffman编码查找表
func init() {
	for k := range 64 {
		jpegZigZagPos[jpegNaturalOrder[k]] = uint8(k)
	}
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
	copy(jpegStdHuff4[0:256], jpegStdDCLumLUT[:])
	copy(jpegStdHuff4[256:512], jpegStdACLumLUT[:])
	copy(jpegStdHuff4[512:768], jpegStdDCChromLUT[:])
	copy(jpegStdHuff4[768:1024], jpegStdACChromLUT[:])
}

// NewJPEGStreamEncoder 创建按行或分带流式写出标准ITU-T T.81基线JPEG的流式编码器
// 入参: w 输出流, width 图像宽度, height 图像高度, opts JPEG编码选项
// 返回: *JPEGStreamEncoder 流式编码器, error 参数错误
func NewJPEGStreamEncoder(w io.Writer, width, height int, opts JPEGEncodeOptions) (*JPEGStreamEncoder, error) {
	if w == nil || width <= 0 || height <= 0 || width > 65535 || height > 65535 {
		return nil, ErrInvalid
	}
	quality := opts.Quality
	if quality <= 0 {
		quality = 75
	} else if quality > 100 {
		quality = 100
	}
	workers := opts.Workers
	if workers <= 0 {
		workers = min(8, runtime.GOMAXPROCS(0))
	}
	return &JPEGStreamEncoder{
		dst:     w,
		width:   width,
		height:  height,
		opts:    opts,
		bg:      makeJPEGBgSpec(opts.Background),
		quality: quality,
		workers: workers,
		lumQ:    buildJPEGQuantTable(&jpegStdLumQuant, quality),
	}, nil
}

// WriteSurfaceBand 将单个水平条带Surface顺序编码写入JPEG流
// 入参: ctx 取消Context, band 水平条带表面
// 返回: error 编码、写入或取消错误
func (e *JPEGStreamEncoder) WriteSurfaceBand(ctx context.Context, band *Surface) error {
	if e == nil || e.closed || band == nil || !band.valid() || band.Width != e.width {
		return ErrInvalid
	}
	if band.Format == PixelRGBA8Premul {
		return e.WriteRGBARows(ctx, band.Data, band.Stride, band.Height, true)
	}
	if band.Format == PixelGray8 {
		return e.WriteGrayRows(ctx, band.Data, band.Stride, band.Height)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	rowBuf := make([]byte, e.width*4)
	for y := range band.Height {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				e.err = err
				return err
			}
		}
		for x := range e.width {
			pm := band.PixelPremulAt(x, y)
			o := x * 4
			rowBuf[o] = clampByte(float64(pm.R) * 255.0)
			rowBuf[o+1] = clampByte(float64(pm.G) * 255.0)
			rowBuf[o+2] = clampByte(float64(pm.B) * 255.0)
			rowBuf[o+3] = clampByte(float64(pm.A) * 255.0)
		}
		if err := e.WriteRGBARows(ctx, rowBuf, e.width*4, 1, true); err != nil {
			return err
		}
	}
	return nil
}

// WriteRGBARows 将连续RGBA或NRGBA像素行按16行MCU边界流式编码写入JPEG流
// 入参: ctx 取消Context, pix 像素缓冲起始切片, stride 行跨度, rows 行数, premul 是否预乘
// 返回: error 编码、写入或取消错误
func (e *JPEGStreamEncoder) WriteRGBARows(ctx context.Context, pix []byte, stride, rows int, premul bool) error {
	if e == nil || e.closed || rows < 0 {
		return ErrInvalid
	}
	if rows == 0 {
		return nil
	}
	if e.err != nil {
		return e.err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if e.writtenY+rows > e.height || !validImagePixBuffer(pix, 0, stride, e.width*4, rows) {
		return ErrInvalid
	}
	if err := e.initHeader(false); err != nil {
		return err
	}
	if e.isGray {
		return ErrInvalid
	}
	if e.remRows > 0 && e.remPremul != premul {
		return ErrInvalid
	}
	rowBytes := e.width * 4
	y := 0
	if e.remRows > 0 {
		need := min(16-e.remRows, rows)
		for k := range need {
			dstOff := (e.remRows + k) * rowBytes
			srcOff := k * stride
			copy(e.remPix[dstOff:dstOff+rowBytes], pix[srcOff:srcOff+rowBytes])
		}
		e.remRows += need
		y += need
		e.writtenY += need
		if e.remRows == 16 || e.writtenY == e.height {
			if err := e.encodeStreamRGBAMCUSlice(ctx, e.remPix, rowBytes, e.remRows, e.remPremul); err != nil {
				return err
			}
			e.remRows = 0
		}
	}
	for y+16 <= rows {
		if err := ctx.Err(); err != nil {
			e.err = err
			return err
		}
		availRows := rows - y
		fullStrips := availRows / 16
		if err := e.encodeStreamRGBAMCUSlice(ctx, pix[y*stride:], stride, fullStrips*16, premul); err != nil {
			return err
		}
		step := fullStrips * 16
		y += step
		e.writtenY += step
	}
	if rem := rows - y; rem > 0 {
		if e.writtenY+rem == e.height {
			if err := e.encodeStreamRGBAMCUSlice(ctx, pix[y*stride:], stride, rem, premul); err != nil {
				return err
			}
			e.writtenY += rem
			return nil
		}
		if cap(e.remPix) < 16*rowBytes {
			e.remPix = make([]byte, 16*rowBytes)
		}
		e.remPix = e.remPix[:16*rowBytes]
		for k := range rem {
			copy(e.remPix[k*rowBytes:(k+1)*rowBytes], pix[(y+k)*stride:(y+k)*stride+rowBytes])
		}
		e.remRows = rem
		e.remPremul = premul
		e.writtenY += rem
	}
	return nil
}

// WriteGrayRows 将连续单字节灰度行按8行MCU边界流式编码写入单通道灰度JPEG流
// 入参: ctx 取消Context, pix 灰度像素缓冲, stride 行跨度, rows 行数
// 返回: error 编码、写入或取消错误
func (e *JPEGStreamEncoder) WriteGrayRows(ctx context.Context, pix []byte, stride, rows int) error {
	if e == nil || e.closed || rows < 0 {
		return ErrInvalid
	}
	if rows == 0 {
		return nil
	}
	if e.err != nil {
		return e.err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if e.writtenY+rows > e.height || !validImagePixBuffer(pix, 0, stride, e.width, rows) {
		return ErrInvalid
	}
	if err := e.initHeader(true); err != nil {
		return err
	}
	if !e.isGray {
		return ErrInvalid
	}
	if e.remRows > 0 && e.remGrayRGBA {
		return ErrInvalid
	}
	y := 0
	if e.remRows > 0 {
		need := min(8-e.remRows, rows)
		for k := range need {
			copy(e.remPix[(e.remRows+k)*e.width:(e.remRows+k+1)*e.width], pix[k*stride:k*stride+e.width])
		}
		e.remRows += need
		y += need
		e.writtenY += need
		if e.remRows == 8 || e.writtenY == e.height {
			if err := e.encodeStreamGrayMCUSlice(ctx, e.remPix, e.width, e.remRows); err != nil {
				return err
			}
			e.remRows = 0
		}
	}
	for y+8 <= rows {
		if err := ctx.Err(); err != nil {
			e.err = err
			return err
		}
		fullStrips := (rows - y) / 8
		if err := e.encodeStreamGrayMCUSlice(ctx, pix[y*stride:], stride, fullStrips*8); err != nil {
			return err
		}
		step := fullStrips * 8
		y += step
		e.writtenY += step
	}
	if rem := rows - y; rem > 0 {
		if e.writtenY+rem == e.height {
			if err := e.encodeStreamGrayMCUSlice(ctx, pix[y*stride:], stride, rem); err != nil {
				return err
			}
			e.writtenY += rem
			return nil
		}
		if cap(e.remPix) < 8*e.width {
			e.remPix = make([]byte, 8*e.width)
		}
		e.remPix = e.remPix[:8*e.width]
		for k := range rem {
			copy(e.remPix[k*e.width:(k+1)*e.width], pix[(y+k)*stride:(y+k)*stride+e.width])
		}
		e.remRows = rem
		e.remGrayRGBA = false
		e.writtenY += rem
	}
	return nil
}

// WriteRGBAGrayRows 将已知纯灰度的连续RGBA或NRGBA像素行按8行MCU边界流式直出为标准单通道灰度JPEG
// 入参: ctx 取消Context, pix 像素缓冲起始切片, stride 行跨度, rows 行数, premul 是否预乘
// 返回: error 编码、写入或取消错误
func (e *JPEGStreamEncoder) WriteRGBAGrayRows(ctx context.Context, pix []byte, stride, rows int, premul bool) error {
	if e == nil || e.closed || rows < 0 {
		return ErrInvalid
	}
	if rows == 0 {
		return nil
	}
	if e.err != nil {
		return e.err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if e.writtenY+rows > e.height || !validImagePixBuffer(pix, 0, stride, e.width*4, rows) {
		return ErrInvalid
	}
	if err := e.initHeader(true); err != nil {
		return err
	}
	if !e.isGray {
		return ErrInvalid
	}
	if e.remRows > 0 && (!e.remGrayRGBA || e.remPremul != premul) {
		return ErrInvalid
	}
	rowBytes := e.width * 4
	y := 0
	if e.remRows > 0 {
		need := min(8-e.remRows, rows)
		for k := range need {
			dstOff := (e.remRows + k) * rowBytes
			srcOff := k * stride
			copy(e.remPix[dstOff:dstOff+rowBytes], pix[srcOff:srcOff+rowBytes])
		}
		e.remRows += need
		y += need
		e.writtenY += need
		if e.remRows == 8 || e.writtenY == e.height {
			if err := e.encodeStreamRGBAGrayMCUSlice(ctx, e.remPix, rowBytes, e.remRows, e.remPremul); err != nil {
				return err
			}
			e.remRows = 0
		}
	}
	for y+8 <= rows {
		if err := ctx.Err(); err != nil {
			e.err = err
			return err
		}
		fullStrips := (rows - y) / 8
		if err := e.encodeStreamRGBAGrayMCUSlice(ctx, pix[y*stride:], stride, fullStrips*8, premul); err != nil {
			return err
		}
		step := fullStrips * 8
		y += step
		e.writtenY += step
	}
	if rem := rows - y; rem > 0 {
		if e.writtenY+rem == e.height {
			if err := e.encodeStreamRGBAGrayMCUSlice(ctx, pix[y*stride:], stride, rem, premul); err != nil {
				return err
			}
			e.writtenY += rem
			return nil
		}
		if cap(e.remPix) < 8*rowBytes {
			e.remPix = make([]byte, 8*rowBytes)
		}
		e.remPix = e.remPix[:8*rowBytes]
		for k := range rem {
			copy(e.remPix[k*rowBytes:(k+1)*rowBytes], pix[(y+k)*stride:(y+k)*stride+rowBytes])
		}
		e.remRows = rem
		e.remPremul = premul
		e.remGrayRGBA = true
		e.writtenY += rem
	}
	return nil
}

// Close 结束流式JPEG编码，写出最优Huffman流（若启用）与EOI标记并归还池化资源
// 返回: error 编码或写入错误
func (e *JPEGStreamEncoder) Close() error {
	if e == nil || e.closed {
		return nil
	}
	e.closed = true
	defer func() {
		if e.bw != nil {
			releaseJPEGBitWriter(e.bw)
			e.bw = nil
		}
		if e.coeffBuf != nil {
			e.coeffBuf.data = e.tokens
			releaseJPEGCoeffBuf(e.coeffBuf)
			e.coeffBuf = nil
			e.tokens = nil
		}
	}()
	if e.err != nil {
		return e.err
	}
	if e.writtenY != e.height || !e.headerDone {
		return ErrInvalid
	}
	if !e.opts.OptimizeCoding {
		e.bw.flushPadOnes()
		if err := e.bw.flushBuf(); err != nil {
			return err
		}
		_, err := e.dst.Write([]byte{0xFF, 0xD9})
		return err
	}
	dcLumSpec := buildOptimalJPEGHuffSpec(e.optFreq.dcLum[:])
	acLumSpec := buildOptimalJPEGHuffSpec(e.optFreq.acLum[:])
	dcLumLUT := buildJPEGHuffLUT(dcLumSpec)
	acLumLUT := buildJPEGHuffLUT(acLumSpec)
	var dcChromSpec, acChromSpec jpegHuffSpec
	var dcChromLUT, acChromLUT jpegHuffLUT
	if !e.isGray {
		dcChromSpec = buildOptimalJPEGHuffSpec(e.optFreq.dcChrom[:])
		acChromSpec = buildOptimalJPEGHuffSpec(e.optFreq.acChrom[:])
		dcChromLUT = buildJPEGHuffLUT(dcChromSpec)
		acChromLUT = buildJPEGHuffLUT(acChromSpec)
	}
	if err := writeJPEGHeaders(e.dst, e.width, e.height, e.isGray, e.opts.ExtraSegments, &e.lumQ, &e.chromQ, 0,
		dcLumSpec, acLumSpec, dcChromSpec, acChromSpec); err != nil {
		return err
	}
	var huff4 [1024]uint32
	copy(huff4[0:256], dcLumLUT[:])
	copy(huff4[256:512], acLumLUT[:])
	copy(huff4[512:768], dcChromLUT[:])
	copy(huff4[768:1024], acChromLUT[:])
	bw := acquireJPEGBitWriter(e.dst)
	defer releaseJPEGBitWriter(bw)
	emitJPEGTokenStream(bw, e.tokens, &huff4)
	if bw.err != nil {
		return bw.err
	}
	bw.flushPadOnes()
	if err := bw.flushBuf(); err != nil {
		return err
	}
	_, err := e.dst.Write([]byte{0xFF, 0xD9})
	return err
}

// EncodeJPEG 按ITU-T T.81标准编码基线JPEG图像（彩色4:2:0，纯灰自动直出单通道灰度）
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
	bg := makeJPEGBgSpec(opts.Background)
	isGray := false
	switch src := img.(type) {
	case *image.RGBA:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width*4, height) {
			return ErrInvalid
		}
		isGray = jpegImageIsGray(src.Pix[off:], width, height, src.Stride, true, bg)
	case *image.NRGBA:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width*4, height) {
			return ErrInvalid
		}
		isGray = jpegImageIsGray(src.Pix[off:], width, height, src.Stride, false, bg)
	case *image.Gray:
		if !validImagePixBuffer(src.Pix, src.PixOffset(bounds.Min.X, bounds.Min.Y), src.Stride, width, height) {
			return ErrInvalid
		}
		isGray = true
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
			if err := encodeJPEGStripeDirect(ctx, bw, img, bounds, 0, mcuRows, mcuCols, isGray, bg, &lumQ, &chromQ,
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
				return encodeJPEGStripeDirect(stripeCtx, bw, img, bounds, r0, r1, mcuCols, isGray, bg, &lumQ, &chromQ,
					&jpegStdDCLumLUT, &jpegStdACLumLUT, &jpegStdDCChromLUT, &jpegStdACChromLUT)
			})
	}
	return encodeJPEGOptimized(ctx, w, img, bounds, width, height, mcuRows, mcuCols, rowsPerStripe, numStripes, restartInterval, workers, isGray, bg,
		opts.ExtraSegments, &lumQ, &chromQ)
}

// makeJPEGBgSpec 将可选背景色指针转换为快速整数融合结构
// 入参: bg 可选背景色指针
// 返回: jpegBgSpec 背景色融合参数
func makeJPEGBgSpec(bg *Color) jpegBgSpec {
	if bg == nil {
		return jpegBgSpec{}
	}
	px := bg.ToRGBA8()
	return jpegBgSpec{
		enabled: true,
		white:   px.R == 255 && px.G == 255 && px.B == 255,
		r:       uint32(px.R),
		g:       uint32(px.G),
		b:       uint32(px.B),
	}
}

// jpegCoeffTier 返回满足n个int16元素的最小分档索引与分档长度，超限返回-1
// 入参: n 所需int16元素个数
// 返回: int 分档索引, int 分档元素个数
func jpegCoeffTier(n int) (int, int) {
	if n <= 0 || n > jpegMaxPooledCoeffLen {
		return -1, n
	}
	for i, capLen := range jpegCoeffTierLens {
		if n <= capLen {
			return i, capLen
		}
	}
	return -1, n
}

// acquireJPEGCoeffBuf 从受尺寸分档与总字节上限管控的强热池与sync.Pool溢流层借用Token缓冲
// 入参: n 预估所需uint32元素容量
// 返回: *jpegCoeffBuf 池缓冲封装, []uint32 长度为0的目标切片
func acquireJPEGCoeffBuf(n int) (*jpegCoeffBuf, []uint32) {
	tier, allocLen := jpegCoeffTier(n)
	if tier < 0 {
		data := make([]uint32, 0, max(n, 0))
		return &jpegCoeffBuf{data: data, tier: -1}, data
	}
	b := &jpegCoeffPool.buckets[tier]
	b.mu.Lock()
	var cb *jpegCoeffBuf
	if l := len(b.entries); l > 0 {
		cb = b.entries[l-1]
		b.entries[l-1] = nil
		b.entries = b.entries[:l-1]
	}
	b.mu.Unlock()
	if cb != nil {
		jpegCoeffPool.totalBytes.Add(-int64(allocLen) * 4)
		return cb, cb.data[:0]
	}
	if v := jpegCoeffPool.overflow[tier].Get(); v != nil {
		cb = v.(*jpegCoeffBuf)
		return cb, cb.data[:0]
	}
	data := make([]uint32, 0, allocLen)
	return &jpegCoeffBuf{data: data, tier: tier}, data
}

// releaseJPEGCoeffBuf 按分档上限与总字节预算归还Token缓冲，超预算时退入sync.Pool溢流层复用
// 入参: cb Token缓冲封装
func releaseJPEGCoeffBuf(cb *jpegCoeffBuf) {
	if cb == nil {
		return
	}
	c := cap(cb.data)
	tier, allocLen := jpegCoeffTier(c)
	if tier < 0 || c != allocLen || tier >= len(jpegCoeffTierCaps) {
		return
	}
	cb.tier = tier
	cb.data = cb.data[:0]
	allocBytes := int64(allocLen) * 4
	maxCount := jpegCoeffTierCaps[tier]
	for {
		cur := jpegCoeffPool.totalBytes.Load()
		if cur+allocBytes > jpegMaxPooledCoeffBytes {
			jpegCoeffPool.overflow[tier].Put(cb)
			return
		}
		if jpegCoeffPool.totalBytes.CompareAndSwap(cur, cur+allocBytes) {
			break
		}
	}
	b := &jpegCoeffPool.buckets[tier]
	b.mu.Lock()
	if len(b.entries) < maxCount {
		b.entries = append(b.entries, cb)
		b.mu.Unlock()
		return
	}
	b.mu.Unlock()
	jpegCoeffPool.totalBytes.Add(-allocBytes)
	jpegCoeffPool.overflow[tier].Put(cb)
}

// acquireJPEGStripeBuf 从对象池借用条带输出缓冲并按预估容量扩容
// 入参: est 预估字节容量
// 返回: *bytes.Buffer 复用缓冲
func acquireJPEGStripeBuf(est int) *bytes.Buffer {
	buf := jpegStripeBufPool.Get().(*bytes.Buffer)
	buf.Reset()
	if est > 0 && buf.Cap() < est {
		buf.Grow(est)
	}
	return buf
}

// releaseJPEGStripeBuf 按容量上限归还条带输出缓冲至对象池
// 入参: buf 待归还缓冲
func releaseJPEGStripeBuf(buf *bytes.Buffer) {
	if buf == nil || buf.Cap() > jpegMaxPooledStripeCap {
		return
	}
	buf.Reset()
	jpegStripeBufPool.Put(buf)
}

// blendPremulRGBWithBg 将预乘RGBA8像素按可选背景色单遍融合为8位RGB
// 入参: r/g/b/a 预乘通道, bg 背景参数
// 返回: byte/byte/byte 融合后RGB
func blendPremulRGBWithBg(r, g, b, a byte, bg jpegBgSpec) (byte, byte, byte) {
	if !bg.enabled || a == 255 {
		return r, g, b
	}
	inv := uint32(255 - a)
	if bg.white {
		return byte(min(255, uint32(r)+inv)), byte(min(255, uint32(g)+inv)), byte(min(255, uint32(b)+inv))
	}
	return byte(min(255, uint32(r)+div255(bg.r*inv))),
		byte(min(255, uint32(g)+div255(bg.g*inv))),
		byte(min(255, uint32(b)+div255(bg.b*inv)))
}

// blendNRGBAPixelWithBg 将非预乘NRGBA8像素按可选背景色或标准预乘语义转换为8位RGB
// 入参: r/g/b/a 非预乘通道, bg 背景参数
// 返回: byte/byte/byte 融合后RGB
func blendNRGBAPixelWithBg(r, g, b, a byte, bg jpegBgSpec) (byte, byte, byte) {
	if a == 255 {
		return r, g, b
	}
	if !bg.enabled {
		return premulNRGBAPixel(r, g, b, a)
	}
	if a == 0 {
		return byte(bg.r), byte(bg.g), byte(bg.b)
	}
	a32 := uint32(a)
	inv := 255 - a32
	if bg.white {
		return byte(div255(uint32(r)*a32 + 255*inv)),
			byte(div255(uint32(g)*a32 + 255*inv)),
			byte(div255(uint32(b)*a32 + 255*inv))
	}
	return byte(div255(uint32(r)*a32 + bg.r*inv)),
		byte(div255(uint32(g)*a32 + bg.g*inv)),
		byte(div255(uint32(b)*a32 + bg.b*inv))
}

// jpegImageIsGray 高速判定RGBA或NRGBA图像融合背景后是否全为纯灰度（遇首个彩色像素即刻退出）
// 入参: pix 像素切片, width 宽度, height 高度, stride 行跨度, premul 是否预乘, bg 背景色参数
// 返回: bool 是否全图纯灰
func jpegImageIsGray(pix []byte, width, height, stride int, premul bool, bg jpegBgSpec) bool {
	if bg.enabled && (bg.r != bg.g || bg.g != bg.b) {
		return false
	}
	rowBytes := width * 4
	for y := range height {
		row := pix[y*stride : y*stride+rowBytes]
		for i := 0; i < rowBytes; i += 4 {
			if row[i] != row[i+1] || row[i+1] != row[i+2] {
				if premul || row[i+3] != 0 {
					return false
				}
			}
		}
	}
	return true
}

// initHeader 在首带写入时按像素格式确定单通道灰度或4:2:0彩色配置并写出或准备编码状态
// 入参: isGray 是否单通道灰度
// 返回: error 写入错误
func (e *JPEGStreamEncoder) initHeader(isGray bool) error {
	if e.headerDone {
		return nil
	}
	e.headerDone = true
	e.isGray = isGray
	if isGray {
		e.mcuW, e.mcuH = 8, 8
	} else {
		e.mcuW, e.mcuH = 16, 16
		e.chromQ = buildJPEGQuantTable(&jpegStdChromQuant, e.quality)
	}
	e.mcuCols = (e.width + e.mcuW - 1) / e.mcuW
	e.mcuRows = (e.height + e.mcuH - 1) / e.mcuH
	if e.opts.OptimizeCoding {
		blocksPerMCU := 6
		if isGray {
			blocksPerMCU = 1
		}
		e.coeffBuf, e.tokens = acquireJPEGCoeffBuf(e.mcuRows * e.mcuCols * blocksPerMCU * 16)
		return nil
	}
	if err := writeJPEGHeaders(e.dst, e.width, e.height, isGray, e.opts.ExtraSegments, &e.lumQ, &e.chromQ, 0,
		jpegStdDCLumSpec, jpegStdACLumSpec, jpegStdDCChromSpec, jpegStdACChromSpec); err != nil {
		e.err = err
		return err
	}
	e.bw = acquireJPEGBitWriter(e.dst)
	return nil
}

// ensureParBufs 按worker数量复用流式并行编码缓冲区切片
// 入参: n 并发worker数量
// 返回: []jpegStreamWorkerState 复用缓冲区切片
func (e *JPEGStreamEncoder) ensureParBufs(n int) []jpegStreamWorkerState {
	if cap(e.parBufs) < n {
		e.parBufs = make([]jpegStreamWorkerState, n)
	}
	return e.parBufs[:n]
}

// encodeJPEGBlockACTokens 对单个8x8块执行FDCT、量化并产出不含DC的紧凑AC RLE Token
// 入参: raw 8x8像素块, qt 量化表, acTabBase AC表偏移(256或768), acFreq 可选AC频次表, tokens 目标Token切片
// 返回: int16 量化DC系数, uint8 新增AC Token数(0表示无非零AC), []uint32 更新后的Token切片
func encodeJPEGBlockACTokens(raw *[64]int32, qt *jpegQuantTable, acTabBase uint32, acFreq *[256]uint32, tokens []uint32) (int16, uint8, []uint32) {
	jpegFDCTLLM(raw)
	var nat [64]int16
	natMask := simdJPEGQuantizeNatural(raw, &qt.natHalf, &qt.natRecip, &nat)
	dc := int16(quantizeJPEGDC(raw[0], qt))
	acMask := natMask &^ 1
	if acMask == 0 {
		return dc, 0, tokens
	}
	var zz [64]int16
	var nzMask uint64
	for acMask != 0 {
		idx := bits.TrailingZeros64(acMask)
		acMask &= acMask - 1
		k := jpegZigZagPos[idx]
		zz[k] = nat[idx]
		nzMask |= uint64(1) << k
	}
	start := len(tokens)
	prev := 0
	for nzMask != 0 {
		k := bits.TrailingZeros64(nzMask)
		nzMask &= nzMask - 1
		run := k - prev - 1
		prev = k
		for run >= 16 {
			if acFreq != nil {
				acFreq[0xF0]++
			}
			tokens = append(tokens, acTabBase|0xF0)
			run -= 16
		}
		v := int32(zz[k])
		sign := v >> 31
		cat := uint32(bits.Len32(uint32((v ^ sign) - sign)))
		sym := uint32(run<<4) | cat
		if acFreq != nil {
			acFreq[sym]++
		}
		bitsVal := uint32(v+sign) & ((uint32(1) << cat) - 1)
		tokens = append(tokens, (acTabBase|sym)|(cat<<10)|(bitsVal<<14))
	}
	if prev < 63 {
		if acFreq != nil {
			acFreq[0x00]++
		}
		tokens = append(tokens, acTabBase)
	}
	return dc, uint8(len(tokens) - start), tokens
}

// emitJPEGStreamColorChunksDirect 在主Goroutine中按序将多核产出的彩色4:2:0块执行寄存器化64-bit SWAR标准Huffman打包
// 入参: bw 位流写入器, chunks 多核产出块切片, prevY/prevCb/prevCr 当前DC预测值
// 返回: int32/int32/int32 更新后的DC预测值
func emitJPEGStreamColorChunksDirect(bw *jpegBitWriter, chunks []jpegStreamWorkerState, prevY, prevCb, prevCr int32) (int32, int32, int32) {
	huff4 := &jpegStdHuff4
	dc0 := huff4[0]
	eobLum := huff4[256]
	eobLumVal := uint64(uint16(eobLum))
	eobLumBits := uint(eobLum >> 16)
	eobChrom := huff4[768]
	eobChromVal := uint64(uint16(eobChrom))
	eobChromBits := uint(eobChrom >> 16)
	zVal := (uint64(uint16(dc0)) << eobLumBits) | eobLumVal
	zBits := uint(dc0>>16) + eobLumBits
	acc := bw.acc
	nb := bw.nbits
	pos := bw.n
	buf := bw.buf[:]
	_ = buf[16384+511]
	for ci := range chunks {
		mcus := chunks[ci].colorMCUs
		acToks := chunks[ci].acTokens
		acPos := 0
		for mi := range mcus {
			m := &mcus[mi]
			if m.flags != 0 {
				if pos >= 16384 {
					bw.n = pos
					if bw.flushBuf() != nil {
						bw.acc = 0
						bw.nbits = 0
						return prevY, prevCb, prevCr
					}
					pos = 0
				}
				dcY := int32(m.dc[0])
				diff := dcY - prevY
				prevY = dcY
				var val uint64
				var bitsN uint
				if diff == 0 {
					val = zVal
					bitsN = zBits
				} else {
					sign := diff >> 31
					cat := uint(bits.Len32(uint32((diff ^ sign) - sign)))
					p := huff4[cat]
					val = (((uint64(uint16(p)) << cat) | (uint64(diff+sign) & ((uint64(1) << cat) - 1))) << eobLumBits) | eobLumVal
					bitsN = uint(p>>16) + cat + eobLumBits
				}
				if nb+bitsN < 64 {
					acc = (acc << bitsN) | val
					nb += bitsN
				} else {
					rem := nb + bitsN - 64
					w64 := (acc << (64 - nb)) | (val >> rem)
					acc = val
					nb = rem
					if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
						binary.BigEndian.PutUint64(buf[pos:], w64)
						pos += 8
					} else {
						pos = writeJPEGStuffed64(buf, pos, w64)
					}
				}
				for range 3 {
					if nb+zBits < 64 {
						acc = (acc << zBits) | zVal
						nb += zBits
					} else {
						rem := nb + zBits - 64
						w64 := (acc << (64 - nb)) | (zVal >> rem)
						acc = zVal
						nb = rem
						if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
							binary.BigEndian.PutUint64(buf[pos:], w64)
							pos += 8
						} else {
							pos = writeJPEGStuffed64(buf, pos, w64)
						}
					}
				}
				dcCb := int32(m.dc[4])
				diff = dcCb - prevCb
				prevCb = dcCb
				if diff == 0 {
					p := huff4[512]
					val = (uint64(uint16(p)) << eobChromBits) | eobChromVal
					bitsN = uint(p>>16) + eobChromBits
				} else {
					sign := diff >> 31
					cat := uint(bits.Len32(uint32((diff ^ sign) - sign)))
					p := huff4[512+cat]
					val = (((uint64(uint16(p)) << cat) | (uint64(diff+sign) & ((uint64(1) << cat) - 1))) << eobChromBits) | eobChromVal
					bitsN = uint(p>>16) + cat + eobChromBits
				}
				if nb+bitsN < 64 {
					acc = (acc << bitsN) | val
					nb += bitsN
				} else {
					rem := nb + bitsN - 64
					w64 := (acc << (64 - nb)) | (val >> rem)
					acc = val
					nb = rem
					if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
						binary.BigEndian.PutUint64(buf[pos:], w64)
						pos += 8
					} else {
						pos = writeJPEGStuffed64(buf, pos, w64)
					}
				}
				dcCr := int32(m.dc[5])
				diff = dcCr - prevCr
				prevCr = dcCr
				if diff == 0 {
					p := huff4[512]
					val = (uint64(uint16(p)) << eobChromBits) | eobChromVal
					bitsN = uint(p>>16) + eobChromBits
				} else {
					sign := diff >> 31
					cat := uint(bits.Len32(uint32((diff ^ sign) - sign)))
					p := huff4[512+cat]
					val = (((uint64(uint16(p)) << cat) | (uint64(diff+sign) & ((uint64(1) << cat) - 1))) << eobChromBits) | eobChromVal
					bitsN = uint(p>>16) + cat + eobChromBits
				}
				if nb+bitsN < 64 {
					acc = (acc << bitsN) | val
					nb += bitsN
				} else {
					rem := nb + bitsN - 64
					w64 := (acc << (64 - nb)) | (val >> rem)
					acc = val
					nb = rem
					if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
						binary.BigEndian.PutUint64(buf[pos:], w64)
						pos += 8
					} else {
						pos = writeJPEGStuffed64(buf, pos, w64)
					}
				}
				continue
			}
			for bi := range 6 {
				if pos >= 16384 {
					bw.n = pos
					if bw.flushBuf() != nil {
						bw.acc = 0
						bw.nbits = 0
						return prevY, prevCb, prevCr
					}
					pos = 0
				}
				dc := int32(m.dc[bi])
				var diff int32
				var dcBase uint
				var eVal uint64
				var eBits uint
				if bi < 4 {
					diff = dc - prevY
					prevY = dc
					dcBase = 0
					eVal = eobLumVal
					eBits = eobLumBits
				} else if bi == 4 {
					diff = dc - prevCb
					prevCb = dc
					dcBase = 512
					eVal = eobChromVal
					eBits = eobChromBits
				} else {
					diff = dc - prevCr
					prevCr = dc
					dcBase = 512
					eVal = eobChromVal
					eBits = eobChromBits
				}
				var dcVal uint64
				var dcBits uint
				if diff == 0 {
					p := huff4[dcBase]
					dcVal = uint64(uint16(p))
					dcBits = uint(p >> 16)
				} else {
					sign := diff >> 31
					cat := uint(bits.Len32(uint32((diff ^ sign) - sign)))
					p := huff4[dcBase+cat]
					dcVal = (uint64(uint16(p)) << cat) | (uint64(diff+sign) & ((uint64(1) << cat) - 1))
					dcBits = uint(p>>16) + cat
				}
				if nb+dcBits < 64 {
					acc = (acc << dcBits) | dcVal
					nb += dcBits
				} else {
					rem := nb + dcBits - 64
					w64 := (acc << (64 - nb)) | (dcVal >> rem)
					acc = dcVal
					nb = rem
					if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
						binary.BigEndian.PutUint64(buf[pos:], w64)
						pos += 8
					} else {
						pos = writeJPEGStuffed64(buf, pos, w64)
					}
				}
				nAC := int(m.acLen[bi])
				if nAC == 0 {
					if nb+eBits < 64 {
						acc = (acc << eBits) | eVal
						nb += eBits
					} else {
						rem := nb + eBits - 64
						w64 := (acc << (64 - nb)) | (eVal >> rem)
						acc = eVal
						nb = rem
						if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
							binary.BigEndian.PutUint64(buf[pos:], w64)
							pos += 8
						} else {
							pos = writeJPEGStuffed64(buf, pos, w64)
						}
					}
					continue
				}
				for _, tok := range acToks[acPos : acPos+nAC] {
					p := huff4[tok&0x3FF]
					cat := uint((tok >> 10) & 0xF)
					bitsN := uint(p>>16) + cat
					val := (uint64(uint16(p)) << cat) | uint64(tok>>14)
					if nb+bitsN < 64 {
						acc = (acc << bitsN) | val
						nb += bitsN
						continue
					}
					rem := nb + bitsN - 64
					w64 := (acc << (64 - nb)) | (val >> rem)
					acc = val
					nb = rem
					if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
						binary.BigEndian.PutUint64(buf[pos:], w64)
						pos += 8
					} else {
						pos = writeJPEGStuffed64(buf, pos, w64)
					}
				}
				acPos += nAC
			}
		}
	}
	if nb == 0 {
		bw.acc = 0
	} else {
		bw.acc = acc & ((uint64(1) << nb) - 1)
	}
	bw.nbits = nb
	bw.n = pos
	return prevY, prevCb, prevCr
}

// emitJPEGStreamGrayChunksDirect 在主Goroutine中按序将多核产出的灰度8x8块执行寄存器化64-bit SWAR标准Huffman打包
// 入参: bw 位流写入器, chunks 多核产出块切片, prevY 当前DC预测值
// 返回: int32 更新后的DC预测值
func emitJPEGStreamGrayChunksDirect(bw *jpegBitWriter, chunks []jpegStreamWorkerState, prevY int32) int32 {
	huff4 := &jpegStdHuff4
	eobLum := huff4[256]
	eobVal := uint64(uint16(eobLum))
	eobBits := uint(eobLum >> 16)
	acc := bw.acc
	nb := bw.nbits
	pos := bw.n
	buf := bw.buf[:]
	_ = buf[16384+511]
	for ci := range chunks {
		blks := chunks[ci].grayBlocks
		acToks := chunks[ci].acTokens
		acPos := 0
		for bi := range blks {
			if pos >= 16384 {
				bw.n = pos
				if bw.flushBuf() != nil {
					bw.acc = 0
					bw.nbits = 0
					return prevY
				}
				pos = 0
			}
			dc := int32(blks[bi].dc)
			diff := dc - prevY
			prevY = dc
			var dcVal uint64
			var dcBits uint
			if diff == 0 {
				p := huff4[0]
				dcVal = uint64(uint16(p))
				dcBits = uint(p >> 16)
			} else {
				sign := diff >> 31
				cat := uint(bits.Len32(uint32((diff ^ sign) - sign)))
				p := huff4[cat]
				dcVal = (uint64(uint16(p)) << cat) | (uint64(diff+sign) & ((uint64(1) << cat) - 1))
				dcBits = uint(p>>16) + cat
			}
			if nb+dcBits < 64 {
				acc = (acc << dcBits) | dcVal
				nb += dcBits
			} else {
				rem := nb + dcBits - 64
				w64 := (acc << (64 - nb)) | (dcVal >> rem)
				acc = dcVal
				nb = rem
				if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
					binary.BigEndian.PutUint64(buf[pos:], w64)
					pos += 8
				} else {
					pos = writeJPEGStuffed64(buf, pos, w64)
				}
			}
			nAC := int(blks[bi].acLen)
			if nAC == 0 {
				if nb+eobBits < 64 {
					acc = (acc << eobBits) | eobVal
					nb += eobBits
				} else {
					rem := nb + eobBits - 64
					w64 := (acc << (64 - nb)) | (eobVal >> rem)
					acc = eobVal
					nb = rem
					if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
						binary.BigEndian.PutUint64(buf[pos:], w64)
						pos += 8
					} else {
						pos = writeJPEGStuffed64(buf, pos, w64)
					}
				}
				continue
			}
			for _, tok := range acToks[acPos : acPos+nAC] {
				p := huff4[tok&0x3FF]
				cat := uint((tok >> 10) & 0xF)
				bitsN := uint(p>>16) + cat
				val := (uint64(uint16(p)) << cat) | uint64(tok>>14)
				if nb+bitsN < 64 {
					acc = (acc << bitsN) | val
					nb += bitsN
					continue
				}
				rem := nb + bitsN - 64
				w64 := (acc << (64 - nb)) | (val >> rem)
				acc = val
				nb = rem
				if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
					binary.BigEndian.PutUint64(buf[pos:], w64)
					pos += 8
				} else {
					pos = writeJPEGStuffed64(buf, pos, w64)
				}
			}
			acPos += nAC
		}
	}
	if nb == 0 {
		bw.acc = 0
	} else {
		bw.acc = acc & ((uint64(1) << nb) - 1)
	}
	bw.nbits = nb
	bw.n = pos
	return prevY
}

// mergeJPEGStreamColorChunksTokens 按序合并多核产出的彩色MCU Token并累加最优Huffman频次
// 入参: chunks 多核产出块切片
func (e *JPEGStreamEncoder) mergeJPEGStreamColorChunksTokens(chunks []jpegStreamWorkerState) {
	sf := &e.optFreq
	prevY, prevCb, prevCr := e.prevY, e.prevCb, e.prevCr
	tokens := e.tokens
	for ci := range chunks {
		ch := &chunks[ci]
		for k := range 256 {
			sf.acLum[k] += ch.acLum[k]
			sf.acChrom[k] += ch.acChrom[k]
		}
		acToks := ch.acTokens
		acPos := 0
		for mi := range ch.colorMCUs {
			m := &ch.colorMCUs[mi]
			if m.flags != 0 {
				dcY, dcCb, dcCr := int32(m.dc[0]), int32(m.dc[4]), int32(m.dc[5])
				var tDCY uint32
				if diff := dcY - prevY; diff == 0 {
					sf.dcLum[0]++
				} else {
					sign := diff >> 31
					cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
					sf.dcLum[cat]++
					bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
					tDCY = cat | (cat << 10) | (bitsVal << 14)
				}
				sf.dcLum[0] += 3
				sf.acLum[0x00] += 4
				tDCCb := uint32(512)
				if diff := dcCb - prevCb; diff == 0 {
					sf.dcChrom[0]++
				} else {
					sign := diff >> 31
					cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
					sf.dcChrom[cat]++
					bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
					tDCCb = (512 | cat) | (cat << 10) | (bitsVal << 14)
				}
				tDCCr := uint32(512)
				if diff := dcCr - prevCr; diff == 0 {
					sf.dcChrom[0]++
				} else {
					sign := diff >> 31
					cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
					sf.dcChrom[cat]++
					bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
					tDCCr = (512 | cat) | (cat << 10) | (bitsVal << 14)
				}
				sf.acChrom[0x00] += 2
				tokens = append(tokens, tDCY, 256, 0, 256, 0, 256, 0, 256, tDCCb, 768, tDCCr, 768)
				prevY, prevCb, prevCr = dcY, dcCb, dcCr
				continue
			}
			for bi := range 6 {
				dc := int32(m.dc[bi])
				var diff int32
				var dcBase, acBase uint32
				var dcFreq *[16]uint32
				var acFreq *[256]uint32
				if bi < 4 {
					diff = dc - prevY
					prevY = dc
					dcBase, acBase = 0, 256
					dcFreq, acFreq = &sf.dcLum, &sf.acLum
				} else if bi == 4 {
					diff = dc - prevCb
					prevCb = dc
					dcBase, acBase = 512, 768
					dcFreq, acFreq = &sf.dcChrom, &sf.acChrom
				} else {
					diff = dc - prevCr
					prevCr = dc
					dcBase, acBase = 512, 768
					dcFreq, acFreq = &sf.dcChrom, &sf.acChrom
				}
				if diff == 0 {
					dcFreq[0]++
					tokens = append(tokens, dcBase)
				} else {
					sign := diff >> 31
					cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
					dcFreq[cat]++
					bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
					tokens = append(tokens, (dcBase|cat)|(cat<<10)|(bitsVal<<14))
				}
				nAC := int(m.acLen[bi])
				if nAC == 0 {
					acFreq[0x00]++
					tokens = append(tokens, acBase)
				} else {
					tokens = append(tokens, acToks[acPos:acPos+nAC]...)
					acPos += nAC
				}
			}
		}
	}
	e.tokens = tokens
	e.prevY, e.prevCb, e.prevCr = prevY, prevCb, prevCr
}

// mergeJPEGStreamGrayChunksTokens 按序合并多核产出的灰度8x8块Token并累加最优Huffman频次
// 入参: chunks 多核产出块切片
func (e *JPEGStreamEncoder) mergeJPEGStreamGrayChunksTokens(chunks []jpegStreamWorkerState) {
	sf := &e.optFreq
	prevY := e.prevY
	tokens := e.tokens
	for ci := range chunks {
		ch := &chunks[ci]
		for k := range 256 {
			sf.acLum[k] += ch.acLum[k]
		}
		acToks := ch.acTokens
		acPos := 0
		for bi := range ch.grayBlocks {
			dc := int32(ch.grayBlocks[bi].dc)
			if diff := dc - prevY; diff == 0 {
				sf.dcLum[0]++
				tokens = append(tokens, 0)
			} else {
				sign := diff >> 31
				cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
				sf.dcLum[cat]++
				bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
				tokens = append(tokens, cat|(cat<<10)|(bitsVal<<14))
			}
			prevY = dc
			nAC := int(ch.grayBlocks[bi].acLen)
			if nAC == 0 {
				sf.acLum[0x00]++
				tokens = append(tokens, 256)
			} else {
				tokens = append(tokens, acToks[acPos:acPos+nAC]...)
				acPos += nAC
			}
		}
	}
	e.tokens = tokens
	e.prevY = prevY
}

// encodeStreamRGBAMCUSlice 编码条带内完整或末尾残余的4:2:0彩色MCU行，支持多核并发色空间转换、FDCT与量化
// 入参: ctx 取消Context, pix 像素起点, stride 行跨度, sliceH 本段高度, premul 是否预乘
// 返回: error 编码或取消错误
func (e *JPEGStreamEncoder) encodeStreamRGBAMCUSlice(ctx context.Context, pix []byte, stride, sliceH int, premul bool) error {
	nMR := (sliceH + 15) / 16
	if e.workers > 1 && nMR >= 2 && nMR*e.mcuCols >= 16 {
		nW := min(e.workers, nMR)
		chunks := e.ensureParBufs(nW)
		optCoding := e.opts.OptimizeCoding
		var wg sync.WaitGroup
		wg.Add(nW)
		for wi := range nW {
			r0 := wi * nMR / nW
			r1 := (wi + 1) * nMR / nW
			st := &chunks[wi]
			go func() {
				defer wg.Done()
				st.err = nil
				if optCoding {
					clear(st.acLum[:])
					clear(st.acChrom[:])
				}
				needMCUs := (r1 - r0) * e.mcuCols
				if cap(st.colorMCUs) < needMCUs {
					st.colorMCUs = make([]jpegStreamColorMCU, needMCUs)
				} else {
					st.colorMCUs = st.colorMCUs[:needMCUs]
				}
				st.acTokens = st.acTokens[:0]
				var yBlocks [4][64]int32
				var cb, cr [64]int32
				var acLumFreq, acChromFreq *[256]uint32
				if optCoding {
					acLumFreq = &st.acLum
					acChromFreq = &st.acChrom
				}
				outIdx := 0
				for localMR := r0; localMR < r1; localMR++ {
					if (localMR-r0)&3 == 0 {
						if err := ctx.Err(); err != nil {
							st.err = err
							return
						}
					}
					my := localMR * 16
					for mc := range e.mcuCols {
						mx := mc * 16
						full := mx+16 <= e.width && my+16 <= sliceH
						m := &st.colorMCUs[outIdx]
						outIdx++
						if p0, ok := detectUniformRGBA16x16(pix, stride, e.width, sliceH, mx, my, full); ok {
							dcY, dcCb, dcCr := uniformPixelDCs(p0, premul, e.bg, &e.lumQ, &e.chromQ)
							m.dc[0] = int16(dcY)
							m.dc[4] = int16(dcCb)
							m.dc[5] = int16(dcCr)
							m.flags = 1
							continue
						}
						m.flags = 0
						if premul {
							extractRGBABytesMCU420(pix, stride, e.width, sliceH, mx, my, full, e.bg, &yBlocks, &cb, &cr)
						} else {
							extractNRGBABytesMCU420(pix, stride, e.width, sliceH, mx, my, full, e.bg, &yBlocks, &cb, &cr)
						}
						for bi := range 4 {
							m.dc[bi], m.acLen[bi], st.acTokens = encodeJPEGBlockACTokens(&yBlocks[bi], &e.lumQ, 256, acLumFreq, st.acTokens)
						}
						m.dc[4], m.acLen[4], st.acTokens = encodeJPEGBlockACTokens(&cb, &e.chromQ, 768, acChromFreq, st.acTokens)
						m.dc[5], m.acLen[5], st.acTokens = encodeJPEGBlockACTokens(&cr, &e.chromQ, 768, acChromFreq, st.acTokens)
					}
				}
			}()
		}
		wg.Wait()
		for wi := range nW {
			if chunks[wi].err != nil {
				e.err = chunks[wi].err
				return e.err
			}
		}
		if optCoding {
			e.mergeJPEGStreamColorChunksTokens(chunks)
		} else {
			e.prevY, e.prevCb, e.prevCr = emitJPEGStreamColorChunksDirect(e.bw, chunks, e.prevY, e.prevCb, e.prevCr)
			if e.bw.err != nil {
				e.err = e.bw.err
				return e.err
			}
		}
		e.mcuRowIdx += nMR
		return nil
	}
	var yBlocks [4][64]int32
	var cb, cr [64]int32
	for localMR := range nMR {
		if localMR&7 == 0 {
			if err := ctx.Err(); err != nil {
				e.err = err
				return err
			}
		}
		my := localMR * 16
		if e.opts.OptimizeCoding {
			for mc := range e.mcuCols {
				mx := mc * 16
				full := mx+16 <= e.width && my+16 <= sliceH
				if p0, ok := detectUniformRGBA16x16(pix, stride, e.width, sliceH, mx, my, full); ok {
					e.tokens, e.prevY, e.prevCb, e.prevCr = encodeUniformColorMCUTokens(p0, premul, e.bg, &e.lumQ, &e.chromQ, &e.optFreq, e.prevY, e.prevCb, e.prevCr, e.tokens)
					continue
				}
				if premul {
					extractRGBABytesMCU420(pix, stride, e.width, sliceH, mx, my, full, e.bg, &yBlocks, &cb, &cr)
				} else {
					extractNRGBABytesMCU420(pix, stride, e.width, sliceH, mx, my, full, e.bg, &yBlocks, &cb, &cr)
				}
				for bi := range 4 {
					e.tokens, e.prevY = encodeJPEGBlockToTokens(&yBlocks[bi], &e.lumQ, &e.optFreq.dcLum, &e.optFreq.acLum, e.prevY, 0, 256, e.tokens)
				}
				e.tokens, e.prevCb = encodeJPEGBlockToTokens(&cb, &e.chromQ, &e.optFreq.dcChrom, &e.optFreq.acChrom, e.prevCb, 512, 768, e.tokens)
				e.tokens, e.prevCr = encodeJPEGBlockToTokens(&cr, &e.chromQ, &e.optFreq.dcChrom, &e.optFreq.acChrom, e.prevCr, 512, 768, e.tokens)
			}
			e.mcuRowIdx++
			continue
		}
		for mc := range e.mcuCols {
			mx := mc * 16
			full := mx+16 <= e.width && my+16 <= sliceH
			if p0, ok := detectUniformRGBA16x16(pix, stride, e.width, sliceH, mx, my, full); ok {
				e.prevY, e.prevCb, e.prevCr = writeUniformColorMCUDirect(e.bw, p0, premul, e.bg, &e.lumQ, &e.chromQ,
					&jpegStdDCLumLUT, &jpegStdACLumLUT, &jpegStdDCChromLUT, &jpegStdACChromLUT, e.prevY, e.prevCb, e.prevCr)
				if e.bw.err != nil {
					e.err = e.bw.err
					return e.err
				}
				continue
			}
			if premul {
				extractRGBABytesMCU420(pix, stride, e.width, sliceH, mx, my, full, e.bg, &yBlocks, &cb, &cr)
			} else {
				extractNRGBABytesMCU420(pix, stride, e.width, sliceH, mx, my, full, e.bg, &yBlocks, &cb, &cr)
			}
			e.prevY = writeJPEGBlockDirect(e.bw, &yBlocks[0], &e.lumQ, &jpegStdDCLumLUT, &jpegStdACLumLUT, e.prevY)
			e.prevY = writeJPEGBlockDirect(e.bw, &yBlocks[1], &e.lumQ, &jpegStdDCLumLUT, &jpegStdACLumLUT, e.prevY)
			e.prevY = writeJPEGBlockDirect(e.bw, &yBlocks[2], &e.lumQ, &jpegStdDCLumLUT, &jpegStdACLumLUT, e.prevY)
			e.prevY = writeJPEGBlockDirect(e.bw, &yBlocks[3], &e.lumQ, &jpegStdDCLumLUT, &jpegStdACLumLUT, e.prevY)
			e.prevCb = writeJPEGBlockDirect(e.bw, &cb, &e.chromQ, &jpegStdDCChromLUT, &jpegStdACChromLUT, e.prevCb)
			e.prevCr = writeJPEGBlockDirect(e.bw, &cr, &e.chromQ, &jpegStdDCChromLUT, &jpegStdACChromLUT, e.prevCr)
			if e.bw.err != nil {
				e.err = e.bw.err
				return e.err
			}
		}
		e.mcuRowIdx++
	}
	return nil
}

// encodeStreamGrayMCUSlice 编码条带内单通道灰度8x8 MCU行，支持多核并发FDCT与量化
// 入参: ctx 取消Context, pix 灰度像素起点, stride 行跨度, sliceH 本段高度
// 返回: error 编码或取消错误
func (e *JPEGStreamEncoder) encodeStreamGrayMCUSlice(ctx context.Context, pix []byte, stride, sliceH int) error {
	nMR := (sliceH + 7) / 8
	if e.workers > 1 && nMR >= 4 && nMR*e.mcuCols >= 64 {
		nW := min(e.workers, nMR/2)
		chunks := e.ensureParBufs(nW)
		optCoding := e.opts.OptimizeCoding
		var wg sync.WaitGroup
		wg.Add(nW)
		for wi := range nW {
			r0 := wi * nMR / nW
			r1 := (wi + 1) * nMR / nW
			st := &chunks[wi]
			go func() {
				defer wg.Done()
				st.err = nil
				if optCoding {
					clear(st.acLum[:])
				}
				needBlks := (r1 - r0) * e.mcuCols
				if cap(st.grayBlocks) < needBlks {
					st.grayBlocks = make([]jpegStreamGrayBlock, needBlks)
				} else {
					st.grayBlocks = st.grayBlocks[:needBlks]
				}
				st.acTokens = st.acTokens[:0]
				var blk [64]int32
				var acLumFreq *[256]uint32
				if optCoding {
					acLumFreq = &st.acLum
				}
				outIdx := 0
				for localMR := r0; localMR < r1; localMR++ {
					if (localMR-r0)&7 == 0 {
						if err := ctx.Err(); err != nil {
							st.err = err
							return
						}
					}
					my := localMR * 8
					for mc := range e.mcuCols {
						mx := mc * 8
						gb := &st.grayBlocks[outIdx]
						outIdx++
						if v, ok := detectUniformGray8x8(pix, stride, e.width, sliceH, mx, my); ok {
							gb.dc = int16(quantizeJPEGDC((int32(v)-128)<<6, &e.lumQ))
							gb.acLen = 0
							continue
						}
						extractGrayBytes8x8(pix, stride, e.width, sliceH, mx, my, &blk)
						gb.dc, gb.acLen, st.acTokens = encodeJPEGBlockACTokens(&blk, &e.lumQ, 256, acLumFreq, st.acTokens)
					}
				}
			}()
		}
		wg.Wait()
		for wi := range nW {
			if chunks[wi].err != nil {
				e.err = chunks[wi].err
				return e.err
			}
		}
		if optCoding {
			e.mergeJPEGStreamGrayChunksTokens(chunks)
		} else {
			e.prevY = emitJPEGStreamGrayChunksDirect(e.bw, chunks, e.prevY)
			if e.bw.err != nil {
				e.err = e.bw.err
				return e.err
			}
		}
		e.mcuRowIdx += nMR
		return nil
	}
	var blk [64]int32
	for localMR := range nMR {
		if localMR&15 == 0 {
			if err := ctx.Err(); err != nil {
				e.err = err
				return err
			}
		}
		my := localMR * 8
		if e.opts.OptimizeCoding {
			for mc := range e.mcuCols {
				mx := mc * 8
				if v, ok := detectUniformGray8x8(pix, stride, e.width, sliceH, mx, my); ok {
					e.tokens, e.prevY = encodeUniformGrayBlockTokens(v, &e.lumQ, &e.optFreq.dcLum, &e.optFreq.acLum, e.prevY, e.tokens)
					continue
				}
				extractGrayBytes8x8(pix, stride, e.width, sliceH, mx, my, &blk)
				e.tokens, e.prevY = encodeJPEGBlockToTokens(&blk, &e.lumQ, &e.optFreq.dcLum, &e.optFreq.acLum, e.prevY, 0, 256, e.tokens)
			}
			e.mcuRowIdx++
			continue
		}
		for mc := range e.mcuCols {
			mx := mc * 8
			if v, ok := detectUniformGray8x8(pix, stride, e.width, sliceH, mx, my); ok {
				dc := quantizeJPEGDC((int32(v)-128)<<6, &e.lumQ)
				e.prevY = writeJPEGConstBlock(e.bw, dc, &jpegStdDCLumLUT, &jpegStdACLumLUT, e.prevY)
				if e.bw.err != nil {
					e.err = e.bw.err
					return e.err
				}
				continue
			}
			extractGrayBytes8x8(pix, stride, e.width, sliceH, mx, my, &blk)
			e.prevY = writeJPEGBlockDirect(e.bw, &blk, &e.lumQ, &jpegStdDCLumLUT, &jpegStdACLumLUT, e.prevY)
			if e.bw.err != nil {
				e.err = e.bw.err
				return e.err
			}
		}
		e.mcuRowIdx++
	}
	return nil
}

// encodeStreamRGBAGrayMCUSlice 将纯灰RGBA或NRGBA条带编码为标准单通道灰度8x8 MCU行，支持多核并发FDCT与量化
// 入参: ctx 取消Context, pix RGBA/NRGBA像素起点, stride 行跨度, sliceH 本段高度, premul 是否预乘
// 返回: error 编码或取消错误
func (e *JPEGStreamEncoder) encodeStreamRGBAGrayMCUSlice(ctx context.Context, pix []byte, stride, sliceH int, premul bool) error {
	nMR := (sliceH + 7) / 8
	if e.workers > 1 && nMR >= 4 && nMR*e.mcuCols >= 64 {
		nW := min(e.workers, nMR/2)
		chunks := e.ensureParBufs(nW)
		optCoding := e.opts.OptimizeCoding
		var wg sync.WaitGroup
		wg.Add(nW)
		for wi := range nW {
			r0 := wi * nMR / nW
			r1 := (wi + 1) * nMR / nW
			st := &chunks[wi]
			go func() {
				defer wg.Done()
				st.err = nil
				if optCoding {
					clear(st.acLum[:])
				}
				needBlks := (r1 - r0) * e.mcuCols
				if cap(st.grayBlocks) < needBlks {
					st.grayBlocks = make([]jpegStreamGrayBlock, needBlks)
				} else {
					st.grayBlocks = st.grayBlocks[:needBlks]
				}
				st.acTokens = st.acTokens[:0]
				var blk [64]int32
				var acLumFreq *[256]uint32
				if optCoding {
					acLumFreq = &st.acLum
				}
				outIdx := 0
				for localMR := r0; localMR < r1; localMR++ {
					if (localMR-r0)&7 == 0 {
						if err := ctx.Err(); err != nil {
							st.err = err
							return
						}
					}
					my := localMR * 8
					for mc := range e.mcuCols {
						mx := mc * 8
						gb := &st.grayBlocks[outIdx]
						outIdx++
						if p0, ok := detectUniformRGBAGray8x8(pix, stride, e.width, sliceH, mx, my); ok {
							r, a := byte(p0), byte(p0>>24)
							var v byte
							if premul {
								v, _, _ = blendPremulRGBWithBg(r, r, r, a, e.bg)
							} else {
								v, _, _ = blendNRGBAPixelWithBg(r, r, r, a, e.bg)
							}
							gb.dc = int16(quantizeJPEGDC((int32(v)-128)<<6, &e.lumQ))
							gb.acLen = 0
							continue
						}
						extractRGBAGrayBlock8x8(pix, stride, e.width, sliceH, mx, my, premul, e.bg, &blk)
						gb.dc, gb.acLen, st.acTokens = encodeJPEGBlockACTokens(&blk, &e.lumQ, 256, acLumFreq, st.acTokens)
					}
				}
			}()
		}
		wg.Wait()
		for wi := range nW {
			if chunks[wi].err != nil {
				e.err = chunks[wi].err
				return e.err
			}
		}
		if optCoding {
			e.mergeJPEGStreamGrayChunksTokens(chunks)
		} else {
			e.prevY = emitJPEGStreamGrayChunksDirect(e.bw, chunks, e.prevY)
			if e.bw.err != nil {
				e.err = e.bw.err
				return e.err
			}
		}
		e.mcuRowIdx += nMR
		return nil
	}
	var blk [64]int32
	for localMR := range nMR {
		if localMR&15 == 0 {
			if err := ctx.Err(); err != nil {
				e.err = err
				return err
			}
		}
		my := localMR * 8
		if e.opts.OptimizeCoding {
			for mc := range e.mcuCols {
				mx := mc * 8
				if p0, ok := detectUniformRGBAGray8x8(pix, stride, e.width, sliceH, mx, my); ok {
					r, a := byte(p0), byte(p0>>24)
					var v byte
					if premul {
						v, _, _ = blendPremulRGBWithBg(r, r, r, a, e.bg)
					} else {
						v, _, _ = blendNRGBAPixelWithBg(r, r, r, a, e.bg)
					}
					e.tokens, e.prevY = encodeUniformGrayBlockTokens(v, &e.lumQ, &e.optFreq.dcLum, &e.optFreq.acLum, e.prevY, e.tokens)
					continue
				}
				extractRGBAGrayBlock8x8(pix, stride, e.width, sliceH, mx, my, premul, e.bg, &blk)
				e.tokens, e.prevY = encodeJPEGBlockToTokens(&blk, &e.lumQ, &e.optFreq.dcLum, &e.optFreq.acLum, e.prevY, 0, 256, e.tokens)
			}
			e.mcuRowIdx++
			continue
		}
		for mc := range e.mcuCols {
			mx := mc * 8
			if p0, ok := detectUniformRGBAGray8x8(pix, stride, e.width, sliceH, mx, my); ok {
				r, a := byte(p0), byte(p0>>24)
				var v byte
				if premul {
					v, _, _ = blendPremulRGBWithBg(r, r, r, a, e.bg)
				} else {
					v, _, _ = blendNRGBAPixelWithBg(r, r, r, a, e.bg)
				}
				dc := quantizeJPEGDC((int32(v)-128)<<6, &e.lumQ)
				e.prevY = writeJPEGConstBlock(e.bw, dc, &jpegStdDCLumLUT, &jpegStdACLumLUT, e.prevY)
				if e.bw.err != nil {
					e.err = e.bw.err
					return e.err
				}
				continue
			}
			extractRGBAGrayBlock8x8(pix, stride, e.width, sliceH, mx, my, premul, e.bg, &blk)
			e.prevY = writeJPEGBlockDirect(e.bw, &blk, &e.lumQ, &jpegStdDCLumLUT, &jpegStdACLumLUT, e.prevY)
			if e.bw.err != nil {
				e.err = e.bw.err
				return e.err
			}
		}
		e.mcuRowIdx++
	}
	return nil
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
		half := int32(q) * 4
		rec := ((uint64(1) << 32) + q8 - 1) / q8
		qt.half[k] = half
		qt.recip[k] = rec
		natIdx := jpegNaturalOrder[k]
		qt.natHalf[natIdx] = half
		qt.natRecip[natIdx] = uint32(rec)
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

// writeJPEGStuffed64 将含0xFF字节的64位大端比特字逐字节执行ITU-T T.81 0xFF00字节填充写出
// 入参: buf 目标字节切片, pos 当前写偏移, w 待写出64位大端字
// 返回: int 更新后的写偏移
func writeJPEGStuffed64(buf []byte, pos int, w uint64) int {
	for shift := 56; shift >= 0; shift -= 8 {
		b := byte(w >> uint(shift))
		buf[pos] = b
		pos++
		if b == 0xFF {
			buf[pos] = 0
			pos++
		}
	}
	return pos
}

// putBits 以MSB-first顺序写入低n位比特并使用64-bit无0xFF SWAR批量写出8字节
// 入参: bitsVal 待写入比特值, n 有效比特数(1..32)
func (bw *jpegBitWriter) putBits(bitsVal uint64, n uint) {
	nb := bw.nbits
	if nb+n < 64 {
		bw.acc = (bw.acc << n) | bitsVal
		bw.nbits = nb + n
		return
	}
	rem := nb + n - 64
	w64 := (bw.acc << (64 - nb)) | (bitsVal >> rem)
	if rem == 0 {
		bw.acc = 0
	} else {
		bw.acc = bitsVal & ((uint64(1) << rem) - 1)
	}
	bw.nbits = rem
	pos := bw.n
	if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
		binary.BigEndian.PutUint64(bw.buf[pos:], w64)
		pos += 8
	} else {
		pos = writeJPEGStuffed64(bw.buf[:], pos, w64)
	}
	bw.n = pos
	if pos >= 16384 {
		_ = bw.flushBuf()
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

// jpegFDCTLLM 调度AVX2/NEON或纯Go执行13位定点Loeffler-Ligtenberg-Moschytz快速8x8整数FDCT，输出精确放大8倍
// 入参: b 8x8电平平移像素块指针（就地变换）
func jpegFDCTLLM(b *[64]int32) {
	simdJPEGFDCTLLM(b)
}

// quantizeJPEGDC 对放大8倍的FDCT直流分量执行无除法精确四舍五入量化并夹紧至[-1024,1023]
// 入参: v0 直流系数, qt 量化表
// 返回: int32 量化后直流值
func quantizeJPEGDC(v0 int32, qt *jpegQuantTable) int32 {
	s0 := v0 >> 31
	a0 := (v0 ^ s0) - s0
	q0 := int32((uint64(a0+qt.half[0]) * qt.recip[0]) >> 32)
	dc := (q0 ^ s0) - s0
	if dc > 1023 {
		return 1023
	}
	if dc < -1024 {
		return -1024
	}
	return dc
}

// writeJPEGConstBlock 对全部63个AC系数严格为零的纯色8x8块O(1)直发DC差值与EOB
// 入参: bw 位流写入器, dc 量化直流值, dcLUT/acLUT Huffman表, prevDC 上一DC值
// 返回: int32 更新后的DC值
func writeJPEGConstBlock(bw *jpegBitWriter, dc int32, dcLUT, acLUT *jpegHuffLUT, prevDC int32) int32 {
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
	eob := acLUT[0x00]
	bw.putBits(uint64(uint16(eob)), uint(eob>>16))
	return dc
}

// detectUniformRGBA16x16 使用uint64高速检测16x16 RGBA/NRGBA宏块内全部像素是否完全一致
// 入参: pix 像素切片, stride 行跨度, w/h 尺寸, mx/my 宏块坐标, full 是否完整在界内
// 返回: uint32 统一打包像素, bool 是否纯色
func detectUniformRGBA16x16(pix []byte, stride, w, h, mx, my int, full bool) (uint32, bool) {
	if full {
		baseX := mx * 4
		row0 := pix[my*stride+baseX : my*stride+baseX+64]
		p0 := binary.LittleEndian.Uint32(row0[0:])
		p64 := uint64(p0) | uint64(p0)<<32
		if binary.LittleEndian.Uint64(row0[0:]) != p64 || binary.LittleEndian.Uint64(row0[8:]) != p64 ||
			binary.LittleEndian.Uint64(row0[16:]) != p64 || binary.LittleEndian.Uint64(row0[24:]) != p64 ||
			binary.LittleEndian.Uint64(row0[32:]) != p64 || binary.LittleEndian.Uint64(row0[40:]) != p64 ||
			binary.LittleEndian.Uint64(row0[48:]) != p64 || binary.LittleEndian.Uint64(row0[56:]) != p64 {
			return 0, false
		}
		for y := 1; y < 16; y++ {
			row := pix[(my+y)*stride+baseX : (my+y)*stride+baseX+64]
			if binary.LittleEndian.Uint64(row[0:]) != p64 || binary.LittleEndian.Uint64(row[8:]) != p64 ||
				binary.LittleEndian.Uint64(row[16:]) != p64 || binary.LittleEndian.Uint64(row[24:]) != p64 ||
				binary.LittleEndian.Uint64(row[32:]) != p64 || binary.LittleEndian.Uint64(row[40:]) != p64 ||
				binary.LittleEndian.Uint64(row[48:]) != p64 || binary.LittleEndian.Uint64(row[56:]) != p64 {
				return 0, false
			}
		}
		return p0, true
	}
	rw := min(16, w-mx)
	rh := min(16, h-my)
	baseX := mx * 4
	p0 := binary.LittleEndian.Uint32(pix[my*stride+baseX:])
	for y := range rh {
		row := pix[(my+y)*stride+baseX : (my+y)*stride+baseX+rw*4]
		for x := range rw {
			if binary.LittleEndian.Uint32(row[x*4:]) != p0 {
				return 0, false
			}
		}
	}
	return p0, true
}

// detectUniformGray8x8 使用uint64高速检测单字节灰度8x8块是否纯色
// 入参: pix 像素切片, stride 行跨度, w/h 尺寸, mx/my 块坐标
// 返回: byte 统一灰度值, bool 是否纯色
func detectUniformGray8x8(pix []byte, stride, w, h, mx, my int) (byte, bool) {
	if mx+8 <= w && my+8 <= h {
		v := pix[my*stride+mx]
		v64 := uint64(v) * 0x0101010101010101
		for row := range 8 {
			if binary.LittleEndian.Uint64(pix[(my+row)*stride+mx:]) != v64 {
				return 0, false
			}
		}
		return v, true
	}
	rw := min(8, w-mx)
	rh := min(8, h-my)
	v := pix[my*stride+mx]
	for row := range rh {
		sRow := pix[(my+row)*stride+mx : (my+row)*stride+mx+rw]
		for _, c := range sRow {
			if c != v {
				return 0, false
			}
		}
	}
	return v, true
}

// detectUniformRGBAGray8x8 使用uint64高速检测RGBA/NRGBA灰度8x8块是否纯色
// 入参: pix 像素切片, stride 行跨度, w/h 尺寸, mx/my 块坐标
// 返回: uint32 统一打包像素, bool 是否纯色
func detectUniformRGBAGray8x8(pix []byte, stride, w, h, mx, my int) (uint32, bool) {
	baseX := mx * 4
	if mx+8 <= w && my+8 <= h {
		row0 := pix[my*stride+baseX : my*stride+baseX+32]
		p0 := binary.LittleEndian.Uint32(row0[0:])
		p64 := uint64(p0) | uint64(p0)<<32
		for row := range 8 {
			sRow := pix[(my+row)*stride+baseX : (my+row)*stride+baseX+32]
			if binary.LittleEndian.Uint64(sRow[0:]) != p64 || binary.LittleEndian.Uint64(sRow[8:]) != p64 ||
				binary.LittleEndian.Uint64(sRow[16:]) != p64 || binary.LittleEndian.Uint64(sRow[24:]) != p64 {
				return 0, false
			}
		}
		return p0, true
	}
	rw := min(8, w-mx)
	rh := min(8, h-my)
	p0 := binary.LittleEndian.Uint32(pix[my*stride+baseX:])
	for row := range rh {
		sRow := pix[(my+row)*stride+baseX : (my+row)*stride+baseX+rw*4]
		for x := range rw {
			if binary.LittleEndian.Uint32(sRow[x*4:]) != p0 {
				return 0, false
			}
		}
	}
	return p0, true
}

// uniformPixelDCs 将统一打包RGBA/NRGBA像素直接映射为精确等价的Y/Cb/Cr量化DC系数（零FDCT）
// 入参: p0 打包像素, premul 是否预乘, bg 背景色参数, lumQ/chromQ 量化表
// 返回: int32/int32/int32 量化后Y/Cb/Cr直流系数
func uniformPixelDCs(p0 uint32, premul bool, bg jpegBgSpec, lumQ, chromQ *jpegQuantTable) (int32, int32, int32) {
	r, g, b, a := byte(p0), byte(p0>>8), byte(p0>>16), byte(p0>>24)
	if premul {
		r, g, b = blendPremulRGBWithBg(r, g, b, a, bg)
	} else {
		r, g, b = blendNRGBAPixelWithBg(r, g, b, a, bg)
	}
	yVal := (jpegYR[r] + jpegYG[g] + jpegYB[b]) >> 16
	cbVal := clampJPEGChroma((4*(jpegCbR[r]+jpegCbG[g]+jpegCbBCrR[b]) + (1 << 17)) >> 18)
	crVal := clampJPEGChroma((4*(jpegCbBCrR[r]+jpegCrG[g]+jpegCrB[b]) + (1 << 17)) >> 18)
	return quantizeJPEGDC(yVal<<6, lumQ), quantizeJPEGDC(cbVal<<6, chromQ), quantizeJPEGDC(crVal<<6, chromQ)
}

// writeUniformColorMCUDirect 跳过全部色域转换与6次FDCT直发纯色16x16 MCU位流（数学逐bit等价）
// 入参: bw 位流写入器, p0 统一像素, premul 是否预乘, bg 背景色参数, lumQ/chromQ 量化表, 四组Huffman表, prevY/prevCb/prevCr 上一DC值
// 返回: int32/int32/int32 更新后的Y/Cb/Cr直流值
func writeUniformColorMCUDirect(bw *jpegBitWriter, p0 uint32, premul bool, bg jpegBgSpec, lumQ, chromQ *jpegQuantTable,
	dcLum, acLum, dcChrom, acChrom *jpegHuffLUT, prevY, prevCb, prevCr int32) (int32, int32, int32) {
	dcY, dcCb, dcCr := uniformPixelDCs(p0, premul, bg, lumQ, chromQ)
	prevY = writeJPEGConstBlock(bw, dcY, dcLum, acLum, prevY)
	dc0 := dcLum[0]
	eob := acLum[0x00]
	eobLen := uint(eob >> 16)
	zVal := (uint64(uint16(dc0)) << eobLen) | uint64(uint16(eob))
	zBits := uint(dc0>>16) + eobLen
	bw.putBits(zVal, zBits)
	bw.putBits(zVal, zBits)
	bw.putBits(zVal, zBits)
	prevCb = writeJPEGConstBlock(bw, dcCb, dcChrom, acChrom, prevCb)
	prevCr = writeJPEGConstBlock(bw, dcCr, dcChrom, acChrom, prevCr)
	return prevY, prevCb, prevCr
}

// encodeUniformColorMCUTokens 跳过6次FDCT直接向紧凑RLE Token流写入纯色16x16 MCU的12个符号并统计频次
// 入参: p0 统一像素, premul 是否预乘, bg 背景色参数, lumQ/chromQ 量化表, sf 频次统计, prevY/prevCb/prevCr 上一DC值, tokens 目标Token流
// 返回: []uint32 更新后的Token流, int32/int32/int32 更新后的Y/Cb/Cr直流值
func encodeUniformColorMCUTokens(p0 uint32, premul bool, bg jpegBgSpec, lumQ, chromQ *jpegQuantTable, sf *jpegStripeFreq, prevY, prevCb, prevCr int32, tokens []uint32) ([]uint32, int32, int32, int32) {
	dcY, dcCb, dcCr := uniformPixelDCs(p0, premul, bg, lumQ, chromQ)
	var tDCY uint32
	if diff := dcY - prevY; diff == 0 {
		sf.dcLum[0]++
	} else {
		sign := diff >> 31
		cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
		sf.dcLum[cat]++
		bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
		tDCY = cat | (cat << 10) | (bitsVal << 14)
	}
	sf.dcLum[0] += 3
	sf.acLum[0x00] += 4
	tDCCb := uint32(512)
	if diff := dcCb - prevCb; diff == 0 {
		sf.dcChrom[0]++
	} else {
		sign := diff >> 31
		cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
		sf.dcChrom[cat]++
		bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
		tDCCb = (512 | cat) | (cat << 10) | (bitsVal << 14)
	}
	tDCCr := uint32(512)
	if diff := dcCr - prevCr; diff == 0 {
		sf.dcChrom[0]++
	} else {
		sign := diff >> 31
		cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
		sf.dcChrom[cat]++
		bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
		tDCCr = (512 | cat) | (cat << 10) | (bitsVal << 14)
	}
	sf.acChrom[0x00] += 2
	tokens = append(tokens, tDCY, 256, 0, 256, 0, 256, 0, 256, tDCCb, 768, tDCCr, 768)
	return tokens, dcY, dcCb, dcCr
}

// encodeUniformGrayBlockTokens 跳过FDCT直接向紧凑RLE Token流写入纯灰8x8块的DC与EOB并统计频次
// 入参: v 灰度字节, lumQ 量化表, dcFreq/acFreq 频次表, prevY 上一DC值, tokens 目标Token流
// 返回: []uint32 更新后的Token流, int32 更新后的DC值
func encodeUniformGrayBlockTokens(v byte, lumQ *jpegQuantTable, dcFreq *[16]uint32, acFreq *[256]uint32, prevY int32, tokens []uint32) ([]uint32, int32) {
	dc := quantizeJPEGDC((int32(v)-128)<<6, lumQ)
	var tDC uint32
	if diff := dc - prevY; diff == 0 {
		dcFreq[0]++
	} else {
		sign := diff >> 31
		cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
		dcFreq[cat]++
		bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
		tDC = cat | (cat << 10) | (bitsVal << 14)
	}
	acFreq[0x00]++
	return append(tokens, tDC, 256), dc
}

// encodeJPEGBlockToTokens 对单个8x8块执行FDCT、AVX2顺序量化与nzMask跳跃，单遍统计Huffman频次并产出紧凑RLE Token流
// 入参: raw 8x8像素块, qt 量化表, dcFreq/acFreq 频次表, prevDC 上一DC值, dcTabBase/acTabBase 联合LUT表基址(0/256/512/768), tokens 目标Token流
// 返回: []uint32 更新后的Token流, int32 更新后的DC值
func encodeJPEGBlockToTokens(raw *[64]int32, qt *jpegQuantTable, dcFreq *[16]uint32, acFreq *[256]uint32, prevDC int32, dcTabBase, acTabBase uint32, tokens []uint32) ([]uint32, int32) {
	jpegFDCTLLM(raw)
	var nat [64]int16
	natMask := simdJPEGQuantizeNatural(raw, &qt.natHalf, &qt.natRecip, &nat)
	dc := quantizeJPEGDC(raw[0], qt)
	diff := dc - prevDC
	if diff == 0 {
		dcFreq[0]++
		tokens = append(tokens, dcTabBase)
	} else {
		sign := diff >> 31
		cat := uint32(bits.Len32(uint32((diff ^ sign) - sign)))
		dcFreq[cat]++
		bitsVal := uint32(diff+sign) & ((uint32(1) << cat) - 1)
		tokens = append(tokens, (dcTabBase|cat)|(cat<<10)|(bitsVal<<14))
	}
	acMask := natMask &^ 1
	if acMask == 0 {
		acFreq[0x00]++
		return append(tokens, acTabBase), dc
	}
	var zz [64]int16
	var nzMask uint64
	for acMask != 0 {
		idx := bits.TrailingZeros64(acMask)
		acMask &= acMask - 1
		k := jpegZigZagPos[idx]
		zz[k] = nat[idx]
		nzMask |= uint64(1) << k
	}
	prev := 0
	for nzMask != 0 {
		k := bits.TrailingZeros64(nzMask)
		nzMask &= nzMask - 1
		run := k - prev - 1
		prev = k
		for run >= 16 {
			acFreq[0xF0]++
			tokens = append(tokens, acTabBase|0xF0)
			run -= 16
		}
		v := int32(zz[k])
		sign := v >> 31
		cat := uint32(bits.Len32(uint32((v ^ sign) - sign)))
		sym := uint32(run<<4) | cat
		acFreq[sym]++
		bitsVal := uint32(v+sign) & ((uint32(1) << cat) - 1)
		tokens = append(tokens, (acTabBase|sym)|(cat<<10)|(bitsVal<<14))
	}
	if prev < 63 {
		acFreq[0x00]++
		tokens = append(tokens, acTabBase)
	}
	return tokens, dc
}

// writeJPEGBlockDirect 对单个8x8块融合FDCT、AVX2自然序量化、nzMask位图跳跃与寄存器化64-bit SWAR位流输出
// 入参: bw 位流写入器, raw 8x8像素块, qt 量化表, dcLUT/acLUT Huffman表, prevDC 上一DC值
// 返回: int32 更新后的DC值
func writeJPEGBlockDirect(bw *jpegBitWriter, raw *[64]int32, qt *jpegQuantTable, dcLUT, acLUT *jpegHuffLUT, prevDC int32) int32 {
	jpegFDCTLLM(raw)
	var nat [64]int16
	natMask := simdJPEGQuantizeNatural(raw, &qt.natHalf, &qt.natRecip, &nat)
	dc := quantizeJPEGDC(raw[0], qt)
	if bw.n >= 16384 {
		_ = bw.flushBuf()
	}
	acc := bw.acc
	nb := bw.nbits
	pos := bw.n
	buf := bw.buf[:]
	_ = buf[16384+511]
	diff := dc - prevDC
	var dcVal uint64
	var dcBits uint
	if diff == 0 {
		p := dcLUT[0]
		dcVal = uint64(uint16(p))
		dcBits = uint(p >> 16)
	} else {
		sign := diff >> 31
		cat := uint(bits.Len32(uint32((diff ^ sign) - sign)))
		p := dcLUT[cat]
		dcVal = (uint64(uint16(p)) << cat) | (uint64(diff+sign) & ((uint64(1) << cat) - 1))
		dcBits = uint(p>>16) + cat
	}
	if nb+dcBits < 64 {
		acc = (acc << dcBits) | dcVal
		nb += dcBits
	} else {
		rem := nb + dcBits - 64
		w64 := (acc << (64 - nb)) | (dcVal >> rem)
		acc = dcVal
		nb = rem
		if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
			binary.BigEndian.PutUint64(buf[pos:], w64)
			pos += 8
		} else {
			pos = writeJPEGStuffed64(buf, pos, w64)
		}
	}
	acMask := natMask &^ 1
	if acMask == 0 {
		eob := acLUT[0x00]
		eVal := uint64(uint16(eob))
		eBits := uint(eob >> 16)
		if nb+eBits < 64 {
			acc = (acc << eBits) | eVal
			nb += eBits
		} else {
			rem := nb + eBits - 64
			w64 := (acc << (64 - nb)) | (eVal >> rem)
			acc = eVal
			nb = rem
			if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
				binary.BigEndian.PutUint64(buf[pos:], w64)
				pos += 8
			} else {
				pos = writeJPEGStuffed64(buf, pos, w64)
			}
		}
		if nb == 0 {
			bw.acc = 0
		} else {
			bw.acc = acc & ((uint64(1) << nb) - 1)
		}
		bw.nbits = nb
		bw.n = pos
		return dc
	}
	var zz [64]int16
	var nzMask uint64
	for acMask != 0 {
		idx := bits.TrailingZeros64(acMask)
		acMask &= acMask - 1
		k := jpegZigZagPos[idx]
		zz[k] = nat[idx]
		nzMask |= uint64(1) << k
	}
	zrl := acLUT[0xF0]
	zrlCode, zrlLen := uint64(uint16(zrl)), uint(zrl>>16)
	prev := 0
	for nzMask != 0 {
		k := bits.TrailingZeros64(nzMask)
		nzMask &= nzMask - 1
		run := k - prev - 1
		prev = k
		for run >= 16 {
			if nb+zrlLen < 64 {
				acc = (acc << zrlLen) | zrlCode
				nb += zrlLen
			} else {
				rem := nb + zrlLen - 64
				w64 := (acc << (64 - nb)) | (zrlCode >> rem)
				acc = zrlCode
				nb = rem
				if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
					binary.BigEndian.PutUint64(buf[pos:], w64)
					pos += 8
				} else {
					pos = writeJPEGStuffed64(buf, pos, w64)
				}
			}
			run -= 16
		}
		v := int32(zz[k])
		sign := v >> 31
		cat := uint(bits.Len32(uint32((v ^ sign) - sign)))
		p := acLUT[(run<<4)|int(cat)]
		aVal := (uint64(uint16(p)) << cat) | (uint64(v+sign) & ((uint64(1) << cat) - 1))
		aBits := uint(p>>16) + cat
		if nb+aBits < 64 {
			acc = (acc << aBits) | aVal
			nb += aBits
		} else {
			rem := nb + aBits - 64
			w64 := (acc << (64 - nb)) | (aVal >> rem)
			acc = aVal
			nb = rem
			if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
				binary.BigEndian.PutUint64(buf[pos:], w64)
				pos += 8
			} else {
				pos = writeJPEGStuffed64(buf, pos, w64)
			}
		}
	}
	if prev < 63 {
		eob := acLUT[0x00]
		eVal := uint64(uint16(eob))
		eBits := uint(eob >> 16)
		if nb+eBits < 64 {
			acc = (acc << eBits) | eVal
			nb += eBits
		} else {
			rem := nb + eBits - 64
			w64 := (acc << (64 - nb)) | (eVal >> rem)
			acc = eVal
			nb = rem
			if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
				binary.BigEndian.PutUint64(buf[pos:], w64)
				pos += 8
			} else {
				pos = writeJPEGStuffed64(buf, pos, w64)
			}
		}
	}
	if nb == 0 {
		bw.acc = 0
	} else {
		bw.acc = acc & ((uint64(1) << nb) - 1)
	}
	bw.nbits = nb
	bw.n = pos
	return dc
}

// emitJPEGTokenStream 纯线性查表发射紧凑RLE Token流并采用局部寄存器64-bit无0xFF SWAR批量写出
// 入参: bw 位流写入器, tokens 紧凑Token切片, huff4 合并四表1024项Huffman查找表
func emitJPEGTokenStream(bw *jpegBitWriter, tokens []uint32, huff4 *[1024]uint32) {
	acc := bw.acc
	nb := bw.nbits
	pos := bw.n
	buf := bw.buf[:]
	_ = buf[16384+511]
	nTok := len(tokens)
	for base := 0; base < nTok; base += 64 {
		if pos >= 16384 {
			bw.n = pos
			if bw.flushBuf() != nil {
				bw.acc = 0
				bw.nbits = 0
				return
			}
			pos = 0
		}
		end := min(base+64, nTok)
		chunk := tokens[base:end]
		for _, tok := range chunk {
			p := huff4[tok&0x3FF]
			cat := uint((tok >> 10) & 0xF)
			bitsN := uint(p>>16) + cat
			val := (uint64(uint16(p)) << cat) | uint64(tok>>14)
			if nb+bitsN < 64 {
				acc = (acc << bitsN) | val
				nb += bitsN
				continue
			}
			rem := nb + bitsN - 64
			w64 := (acc << (64 - nb)) | (val >> rem)
			acc = val
			nb = rem
			if ((^w64 - 0x0101010101010101) & w64 & 0x8080808080808080) == 0 {
				binary.BigEndian.PutUint64(buf[pos:], w64)
				pos += 8
			} else {
				pos = writeJPEGStuffed64(buf, pos, w64)
			}
		}
	}
	if nb == 0 {
		bw.acc = 0
	} else {
		bw.acc = acc & ((uint64(1) << nb) - 1)
	}
	bw.nbits = nb
	bw.n = pos
	if pos >= 16384 {
		_ = bw.flushBuf()
	}
}

// extractJPEGMCU420 从源图像提取16x16宏块的四个8x8亮度块与2x2下采样色度块（含边界像素复制与背景融合）
// 入参: img 源图像, bounds 有效矩形, mx/my MCU左上角相对坐标, bg 背景色参数, yBlocks 4个Y块, cb/cr 色度块
func extractJPEGMCU420(img image.Image, bounds image.Rectangle, mx, my int, bg jpegBgSpec, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	w, h := bounds.Dx(), bounds.Dy()
	full := mx+16 <= w && my+16 <= h
	switch src := img.(type) {
	case *image.RGBA:
		extractRGBABytesMCU420(src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):], src.Stride, w, h, mx, my, full, bg, yBlocks, cb, cr)
		return
	case *image.NRGBA:
		extractNRGBABytesMCU420(src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):], src.Stride, w, h, mx, my, full, bg, yBlocks, cb, cr)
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
			r00, g00, b00, a00 := img.At(px0, py0).RGBA()
			r10, g10, b10, a10 := img.At(px1, py0).RGBA()
			r01, g01, b01, a01 := img.At(px0, py1).RGBA()
			r11, g11, b11, a11 := img.At(px1, py1).RGBA()
			R00, G00, B00 := blendPremulRGBWithBg(byte(r00>>8), byte(g00>>8), byte(b00>>8), byte(a00>>8), bg)
			R10, G10, B10 := blendPremulRGBWithBg(byte(r10>>8), byte(g10>>8), byte(b10>>8), byte(a10>>8), bg)
			R01, G01, B01 := blendPremulRGBWithBg(byte(r01>>8), byte(g01>>8), byte(b01>>8), byte(a01>>8), bg)
			R11, G11, B11 := blendPremulRGBWithBg(byte(r11>>8), byte(g11>>8), byte(b11>>8), byte(a11>>8), bg)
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

// rgba16x16AllOpaque 使用64-bit SWAR按行快速判定16x16 RGBA/NRGBA宏块是否全不透明
// 入参: pix 宏块左上角首像素切片, stride 行字节跨度
// 返回: bool 是否全不透明
func rgba16x16AllOpaque(pix []byte, stride int) bool {
	const aMask = uint64(0xFF000000FF000000)
	_ = pix[15*stride+63]
	for row := range 16 {
		off := row * stride
		acc := binary.LittleEndian.Uint64(pix[off:]) &
			binary.LittleEndian.Uint64(pix[off+8:]) &
			binary.LittleEndian.Uint64(pix[off+16:]) &
			binary.LittleEndian.Uint64(pix[off+24:]) &
			binary.LittleEndian.Uint64(pix[off+32:]) &
			binary.LittleEndian.Uint64(pix[off+40:]) &
			binary.LittleEndian.Uint64(pix[off+48:]) &
			binary.LittleEndian.Uint64(pix[off+56:])
		if acc&aMask != aMask {
			return false
		}
	}
	return true
}

// extractRGBABytesMCU420 使用SIMD不透明快通、SIMD背景融合或标量查表提取16x16预乘RGBA宏块亮度与色度块
// 入参: pix 首像素起始切片, stride 行字节跨度, w/h 尺寸, mx/my 宏块坐标, full 是否完整在界内, bg 背景色参数, yBlocks/cb/cr 输出块
func extractRGBABytesMCU420(pix []byte, stride, w, h, mx, my int, full bool, bg jpegBgSpec, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	if full {
		p := pix[my*stride+mx*4:]
		if !bg.enabled || rgba16x16AllOpaque(p, stride) {
			simdExtractRGBAMCU420Opaque(p, stride, yBlocks, cb, cr)
			return
		}
		var tmp [1024]byte
		bgRGB := bg.r | bg.g<<8 | bg.b<<16 | 0xFF000000
		simdBlendPremulBg16x16(tmp[:], p, stride, bgRGB, bg.white)
		simdExtractRGBAMCU420Opaque(tmp[:], 64, yBlocks, cb, cr)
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
			r00, g00, b00 := blendPremulRGBWithBg(row0[o0], row0[o0+1], row0[o0+2], row0[o0+3], bg)
			r10, g10, b10 := blendPremulRGBWithBg(row0[o1], row0[o1+1], row0[o1+2], row0[o1+3], bg)
			r01, g01, b01 := blendPremulRGBWithBg(row1[o0], row1[o0+1], row1[o0+2], row1[o0+3], bg)
			r11, g11, b11 := blendPremulRGBWithBg(row1[o1], row1[o1+1], row1[o1+2], row1[o1+3], bg)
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

// extractNRGBABytesMCU420 使用SIMD不透明快通、SIMD无溢出预乘/背景融合或标量查表提取*image.NRGBA的16x16宏块亮度与2x2色度块
// 入参: pix 首像素起始切片, stride 行字节跨度, w/h 尺寸, mx/my 宏块坐标, full 是否完整在界内, bg 背景色参数, yBlocks/cb/cr 输出块
func extractNRGBABytesMCU420(pix []byte, stride, w, h, mx, my int, full bool, bg jpegBgSpec, yBlocks *[4][64]int32, cb, cr *[64]int32) {
	if full {
		p := pix[my*stride+mx*4:]
		if rgba16x16AllOpaque(p, stride) {
			simdExtractRGBAMCU420Opaque(p, stride, yBlocks, cb, cr)
			return
		}
		var tmp [1024]byte
		bgRGB := bg.r | bg.g<<8 | bg.b<<16 | 0xFF000000
		simdBlendNRGBABg16x16(tmp[:], p, stride, bgRGB, bg.enabled)
		simdExtractRGBAMCU420Opaque(tmp[:], 64, yBlocks, cb, cr)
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
			r00, g00, b00 := blendNRGBAPixelWithBg(row0[o0], row0[o0+1], row0[o0+2], row0[o0+3], bg)
			r10, g10, b10 := blendNRGBAPixelWithBg(row0[o1], row0[o1+1], row0[o1+2], row0[o1+3], bg)
			r01, g01, b01 := blendNRGBAPixelWithBg(row1[o0], row1[o0+1], row1[o0+2], row1[o0+3], bg)
			r11, g11, b11 := blendNRGBAPixelWithBg(row1[o1], row1[o1+1], row1[o1+2], row1[o1+3], bg)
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

// extractGrayBytes8x8 从单字节灰度切片直读8x8亮度块并执行边缘像素复制与电平平移
// 入参: pix 灰度起点切片, stride 行跨度, w/h 尺寸, mx/my 块坐标, dst 输出8x8块
func extractGrayBytes8x8(pix []byte, stride, w, h, mx, my int, dst *[64]int32) {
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

// extractRGBAGrayBlock8x8 从纯灰RGBA或NRGBA切片提取8x8亮度块并融合可选背景色
// 入参: pix 像素起点, stride 行跨度, w/h 尺寸, mx/my 块坐标, premul 是否预乘, bg 背景色参数, dst 输出8x8块
func extractRGBAGrayBlock8x8(pix []byte, stride, w, h, mx, my int, premul bool, bg jpegBgSpec, dst *[64]int32) {
	wMax, hMax := w-1, h-1
	if mx+8 <= w && my+8 <= h {
		baseX := mx * 4
		if premul && !bg.enabled {
			for row := range 8 {
				sRow := pix[(my+row)*stride+baseX : (my+row)*stride+baseX+32]
				do := row * 8
				dst[do+0] = int32(sRow[0]) - 128
				dst[do+1] = int32(sRow[4]) - 128
				dst[do+2] = int32(sRow[8]) - 128
				dst[do+3] = int32(sRow[12]) - 128
				dst[do+4] = int32(sRow[16]) - 128
				dst[do+5] = int32(sRow[20]) - 128
				dst[do+6] = int32(sRow[24]) - 128
				dst[do+7] = int32(sRow[28]) - 128
			}
			return
		}
		for row := range 8 {
			sRow := pix[(my+row)*stride+baseX : (my+row)*stride+baseX+32]
			do := row * 8
			for col := range 8 {
				o := col * 4
				var v byte
				if premul {
					v, _, _ = blendPremulRGBWithBg(sRow[o], sRow[o], sRow[o], sRow[o+3], bg)
				} else {
					v, _, _ = blendNRGBAPixelWithBg(sRow[o], sRow[o], sRow[o], sRow[o+3], bg)
				}
				dst[do+col] = int32(v) - 128
			}
		}
		return
	}
	for row := range 8 {
		sRow := pix[min(my+row, hMax)*stride:]
		do := row * 8
		for col := range 8 {
			o := min(mx+col, wMax) * 4
			var v byte
			if premul {
				v, _, _ = blendPremulRGBWithBg(sRow[o], sRow[o], sRow[o], sRow[o+3], bg)
			} else {
				v, _, _ = blendNRGBAPixelWithBg(sRow[o], sRow[o], sRow[o], sRow[o+3], bg)
			}
			dst[do+col] = int32(v) - 128
		}
	}
}

// encodeJPEGStripeDirect 将指定MCU行区间直接执行纯色快通、FDCT、量化与Huffman编码写入位流
// 入参: ctx 取消Context, bw 位流写入器, img 源图像, bounds 有效矩形, startRow/endRow MCU行范围, mcuCols 每行MCU数, isGray 灰度标记, bg 背景色参数, lumQ/chromQ 量化表, 四组Huffman表
// 返回: error 编码、写入或取消错误
func encodeJPEGStripeDirect(ctx context.Context, bw *jpegBitWriter, img image.Image, bounds image.Rectangle, startRow, endRow, mcuCols int, isGray bool, bg jpegBgSpec,
	lumQ, chromQ *jpegQuantTable, dcLum, acLum, dcChrom, acChrom *jpegHuffLUT) error {
	w, h := bounds.Dx(), bounds.Dy()
	if isGray {
		var blk [64]int32
		var prevY int32
		switch src := img.(type) {
		case *image.Gray:
			pix := src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):]
			stride := src.Stride
			for mr := startRow; mr < endRow; mr++ {
				if (mr-startRow)&15 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				my := mr * 8
				for mc := range mcuCols {
					mx := mc * 8
					if v, ok := detectUniformGray8x8(pix, stride, w, h, mx, my); ok {
						dc := quantizeJPEGDC((int32(v)-128)<<6, lumQ)
						prevY = writeJPEGConstBlock(bw, dc, dcLum, acLum, prevY)
					} else {
						extractGrayBytes8x8(pix, stride, w, h, mx, my, &blk)
						prevY = writeJPEGBlockDirect(bw, &blk, lumQ, dcLum, acLum, prevY)
					}
					if bw.err != nil {
						return bw.err
					}
				}
			}
			return bw.err
		case *image.RGBA, *image.NRGBA:
			var pix []byte
			var stride int
			var premul bool
			if rgba, ok := src.(*image.RGBA); ok {
				pix = rgba.Pix[rgba.PixOffset(bounds.Min.X, bounds.Min.Y):]
				stride = rgba.Stride
				premul = true
			} else {
				nrgba := src.(*image.NRGBA)
				pix = nrgba.Pix[nrgba.PixOffset(bounds.Min.X, bounds.Min.Y):]
				stride = nrgba.Stride
			}
			for mr := startRow; mr < endRow; mr++ {
				if (mr-startRow)&15 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				my := mr * 8
				for mc := range mcuCols {
					mx := mc * 8
					if p0, ok := detectUniformRGBAGray8x8(pix, stride, w, h, mx, my); ok {
						r, a := byte(p0), byte(p0>>24)
						var v byte
						if premul {
							v, _, _ = blendPremulRGBWithBg(r, r, r, a, bg)
						} else {
							v, _, _ = blendNRGBAPixelWithBg(r, r, r, a, bg)
						}
						dc := quantizeJPEGDC((int32(v)-128)<<6, lumQ)
						prevY = writeJPEGConstBlock(bw, dc, dcLum, acLum, prevY)
					} else {
						extractRGBAGrayBlock8x8(pix, stride, w, h, mx, my, premul, bg, &blk)
						prevY = writeJPEGBlockDirect(bw, &blk, lumQ, dcLum, acLum, prevY)
					}
					if bw.err != nil {
						return bw.err
					}
				}
			}
			return bw.err
		}
	}
	var yBlocks [4][64]int32
	var cb, cr [64]int32
	var prevY, prevCb, prevCr int32
	var fastPix []byte
	var fastStride int
	fastPremul := false
	hasFastRGBA := false
	switch src := img.(type) {
	case *image.RGBA:
		fastPix = src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):]
		fastStride = src.Stride
		fastPremul = true
		hasFastRGBA = true
	case *image.NRGBA:
		fastPix = src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):]
		fastStride = src.Stride
		hasFastRGBA = true
	}
	for mr := startRow; mr < endRow; mr++ {
		if (mr-startRow)&7 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		my := mr * 16
		for mc := range mcuCols {
			mx := mc * 16
			if hasFastRGBA {
				full := mx+16 <= w && my+16 <= h
				if p0, ok := detectUniformRGBA16x16(fastPix, fastStride, w, h, mx, my, full); ok {
					prevY, prevCb, prevCr = writeUniformColorMCUDirect(bw, p0, fastPremul, bg, lumQ, chromQ, dcLum, acLum, dcChrom, acChrom, prevY, prevCb, prevCr)
					if bw.err != nil {
						return bw.err
					}
					continue
				}
				if fastPremul {
					extractRGBABytesMCU420(fastPix, fastStride, w, h, mx, my, full, bg, &yBlocks, &cb, &cr)
				} else {
					extractNRGBABytesMCU420(fastPix, fastStride, w, h, mx, my, full, bg, &yBlocks, &cb, &cr)
				}
			} else {
				extractJPEGMCU420(img, bounds, mx, my, bg, &yBlocks, &cb, &cr)
			}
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

// writeJPEGStripesParallel 使用标准DRI/RST0..7重启间隔并发执行条带编码并池化条带缓冲按序流式写出至EOI
// 入参: ctx 取消Context, w 目标输出流, mcuRows/mcuCols/rowsPerStripe/numStripes/workers 网格与并发参数, estPerMCU 预估单MCU字节数, emit 单条带编码回调
// 返回: error 编码、写入或取消错误
func writeJPEGStripesParallel(ctx context.Context, w io.Writer, mcuRows, mcuCols, rowsPerStripe, numStripes, workers, estPerMCU int,
	emit func(stripeCtx context.Context, bw *jpegBitWriter, si, r0, r1 int) error) error {
	type stripeOut struct {
		buf *bytes.Buffer
		err error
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
				buf := acquireJPEGStripeBuf((r1 - r0) * mcuCols * estPerMCU)
				bw := acquireJPEGBitWriter(buf)
				err := emit(stripeCtx, bw, si, r0, r1)
				if err == nil {
					bw.flushPadOnes()
					err = bw.flushBuf()
				}
				releaseJPEGBitWriter(bw)
				if err == nil && si < numStripes-1 {
					buf.Write([]byte{0xFF, byte(0xD0 + (si & 7))})
				}
				results[si] <- stripeOut{buf: buf, err: err}
			}
		}()
	}
	var firstErr error
	for si := range numStripes {
		res := <-results[si]
		if firstErr != nil {
			releaseJPEGStripeBuf(res.buf)
			continue
		}
		if res.err != nil {
			firstErr = res.err
			cancel()
			releaseJPEGStripeBuf(res.buf)
			continue
		}
		if _, err := w.Write(res.buf.Bytes()); err != nil {
			firstErr = err
			cancel()
		}
		releaseJPEGStripeBuf(res.buf)
	}
	if firstErr != nil {
		return firstErr
	}
	_, err := w.Write([]byte{0xFF, 0xD9})
	return err
}

// encodeJPEGOptimized 使用池化紧凑非零RLE Token流执行单遍FDCT量化与频次统计，Pass 2纯线性查表高速发射
// 入参: ctx 取消Context, w 目标输出流, img 源图像, bounds 矩形, width/height/mcuRows/mcuCols/rowsPerStripe/numStripes/restartInterval/workers 图像与并行网格参数, isGray 灰度标记, bg 背景色参数, extraSegments 附加段, lumQ/chromQ 量化表
// 返回: error 编码、写入或取消错误
func encodeJPEGOptimized(ctx context.Context, w io.Writer, img image.Image, bounds image.Rectangle,
	width, height, mcuRows, mcuCols, rowsPerStripe, numStripes, restartInterval, workers int, isGray bool, bg jpegBgSpec,
	extraSegments [][]byte, lumQ, chromQ *jpegQuantTable) error {
	blocksPerMCU := 6
	if isGray {
		blocksPerMCU = 1
	}
	stripeBufs := make([]*jpegCoeffBuf, numStripes)
	stripeTokens := make([][]uint32, numStripes)
	defer func() {
		for i, cb := range stripeBufs {
			if cb != nil {
				cb.data = stripeTokens[i]
				releaseJPEGCoeffBuf(cb)
			}
		}
	}()
	stripeFreqs := make([]jpegStripeFreq, numStripes)
	var fastPix []byte
	var fastStride int
	fastPremul := false
	hasFastRGBA := false
	switch src := img.(type) {
	case *image.RGBA:
		fastPix = src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):]
		fastStride = src.Stride
		fastPremul = true
		hasFastRGBA = true
	case *image.NRGBA:
		fastPix = src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):]
		fastStride = src.Stride
		hasFastRGBA = true
	}
	quantizeStripe := func(runCtx context.Context, si int) error {
		r0 := si * rowsPerStripe
		r1 := min(r0+rowsPerStripe, mcuRows)
		estToks := (r1 - r0) * mcuCols * blocksPerMCU * 16
		cb, toks := acquireJPEGCoeffBuf(estToks)
		stripeBufs[si] = cb
		sf := &stripeFreqs[si]
		if isGray {
			var blk [64]int32
			var prevY int32
			if gray, ok := img.(*image.Gray); ok {
				pix := gray.Pix[gray.PixOffset(bounds.Min.X, bounds.Min.Y):]
				stride := gray.Stride
				for mr := r0; mr < r1; mr++ {
					if (mr-r0)&15 == 0 {
						if err := runCtx.Err(); err != nil {
							stripeTokens[si] = toks
							return err
						}
					}
					my := mr * 8
					for mc := range mcuCols {
						mx := mc * 8
						if v, ok := detectUniformGray8x8(pix, stride, width, height, mx, my); ok {
							toks, prevY = encodeUniformGrayBlockTokens(v, lumQ, &sf.dcLum, &sf.acLum, prevY, toks)
							continue
						}
						extractGrayBytes8x8(pix, stride, width, height, mx, my, &blk)
						toks, prevY = encodeJPEGBlockToTokens(&blk, lumQ, &sf.dcLum, &sf.acLum, prevY, 0, 256, toks)
					}
				}
				stripeTokens[si] = toks
				return nil
			}
			for mr := r0; mr < r1; mr++ {
				if (mr-r0)&15 == 0 {
					if err := runCtx.Err(); err != nil {
						stripeTokens[si] = toks
						return err
					}
				}
				my := mr * 8
				for mc := range mcuCols {
					mx := mc * 8
					if p0, ok := detectUniformRGBAGray8x8(fastPix, fastStride, width, height, mx, my); ok {
						r, a := byte(p0), byte(p0>>24)
						var v byte
						if fastPremul {
							v, _, _ = blendPremulRGBWithBg(r, r, r, a, bg)
						} else {
							v, _, _ = blendNRGBAPixelWithBg(r, r, r, a, bg)
						}
						toks, prevY = encodeUniformGrayBlockTokens(v, lumQ, &sf.dcLum, &sf.acLum, prevY, toks)
						continue
					}
					extractRGBAGrayBlock8x8(fastPix, fastStride, width, height, mx, my, fastPremul, bg, &blk)
					toks, prevY = encodeJPEGBlockToTokens(&blk, lumQ, &sf.dcLum, &sf.acLum, prevY, 0, 256, toks)
				}
			}
			stripeTokens[si] = toks
			return nil
		}
		var yBlocks [4][64]int32
		var cbBlk, crBlk [64]int32
		var prevY, prevCb, prevCr int32
		for mr := r0; mr < r1; mr++ {
			if (mr-r0)&7 == 0 {
				if err := runCtx.Err(); err != nil {
					stripeTokens[si] = toks
					return err
				}
			}
			my := mr * 16
			for mc := range mcuCols {
				mx := mc * 16
				if hasFastRGBA {
					full := mx+16 <= width && my+16 <= height
					if p0, ok := detectUniformRGBA16x16(fastPix, fastStride, width, height, mx, my, full); ok {
						toks, prevY, prevCb, prevCr = encodeUniformColorMCUTokens(p0, fastPremul, bg, lumQ, chromQ, sf, prevY, prevCb, prevCr, toks)
						continue
					}
					if fastPremul {
						extractRGBABytesMCU420(fastPix, fastStride, width, height, mx, my, full, bg, &yBlocks, &cbBlk, &crBlk)
					} else {
						extractNRGBABytesMCU420(fastPix, fastStride, width, height, mx, my, full, bg, &yBlocks, &cbBlk, &crBlk)
					}
				} else {
					extractJPEGMCU420(img, bounds, mx, my, bg, &yBlocks, &cbBlk, &crBlk)
				}
				for bi := range 4 {
					toks, prevY = encodeJPEGBlockToTokens(&yBlocks[bi], lumQ, &sf.dcLum, &sf.acLum, prevY, 0, 256, toks)
				}
				toks, prevCb = encodeJPEGBlockToTokens(&cbBlk, chromQ, &sf.dcChrom, &sf.acChrom, prevCb, 512, 768, toks)
				toks, prevCr = encodeJPEGBlockToTokens(&crBlk, chromQ, &sf.dcChrom, &sf.acChrom, prevCr, 512, 768, toks)
			}
		}
		stripeTokens[si] = toks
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
	var huff4 [1024]uint32
	copy(huff4[0:256], dcLumLUT[:])
	copy(huff4[256:512], acLumLUT[:])
	copy(huff4[512:768], dcChromLUT[:])
	copy(huff4[768:1024], acChromLUT[:])
	if numStripes == 1 {
		bw := acquireJPEGBitWriter(w)
		defer releaseJPEGBitWriter(bw)
		emitJPEGTokenStream(bw, stripeTokens[0], &huff4)
		if bw.err != nil {
			return bw.err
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
			if err := stripeCtx.Err(); err != nil {
				return err
			}
			emitJPEGTokenStream(bw, stripeTokens[si], &huff4)
			return bw.err
		})
}
