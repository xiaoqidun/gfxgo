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
	"cmp"
	"context"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"io"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
)

// PNG编码常量定义（Adler-32模数、延迟取模跨度、流式IDAT块尺寸、批缓冲、条带池上限与调色板哈希表尺寸）
const (
	pngAdlerMod             = 65521
	pngAdlerNMax            = 5552
	pngIDATBufSize          = 256 << 10
	pngBatchBufSize         = 64 << 10
	pngEncoderMaxBufCap     = 4 << 20
	pngEncoderMaxSlots      = 8
	pngBandPixMaxItemBytes  = 8 << 20
	pngBandPixMaxTotalBytes = 16 << 20
	pngPalHashSize          = 512
	pngPalHashMask          = pngPalHashSize - 1
)

// PNGTextChunk 定义写入PNG文件的tEXt元数据块
type PNGTextChunk struct {
	Keyword string
	Text    string
}

// PNGEncoder 并发安全的可复用无损PNG编码器，持久保留条带工作缓冲、并发条带像素槽与DEFLATE状态以消除GC抖动
type PNGEncoder struct {
	mu      sync.Mutex
	slots   []*pngStripeState
	bandPix []*[]byte
}

// pngStripeState 保存单个PNG条带编码所需的压缩器、批输出、扫描行与5路滤波器候选缓冲
type pngStripeState struct {
	fw    *pngFlateWriter
	buf   bytes.Buffer
	batch []byte
	raw   []byte
	prev  []byte
	cand  [5][]byte
}

// pngIDATWriter 以256KB固定缓冲流式写出标准RFC 2083多IDAT数据块
type pngIDATWriter struct {
	dst io.Writer
	n   int
	buf [pngIDATBufSize]byte
}

// PNGEncodeOptions 定义无损并行PNG编码参数，CompressionLevel为零时默认采用级别5，Workers非正时按核数自动切分条带
// KnownOpaque为true时提示源图全不透明以加速扫描判定，仅在调用方确认图像全不透明时启用
type PNGEncodeOptions struct {
	CompressionLevel int
	Workers          int
	TextChunks       []PNGTextChunk
	Encoder          *PNGEncoder
	KnownOpaque      bool
}

// PNGStreamOptions 配置流式无损PNG编码器的图像尺寸、色彩布局、压缩级别与元数据块
type PNGStreamOptions struct {
	Width            int
	Height           int
	Opaque           bool
	Gray             bool
	CompressionLevel int
	TextChunks       []PNGTextChunk
	Encoder          *PNGEncoder
}

// PNGStreamEncoder 支持按行或按水平条带流式编码标准RFC 2083无损PNG图像，无需整页像素缓冲
type PNGStreamEncoder struct {
	dst        io.Writer
	enc        *PNGEncoder
	iw         *pngIDATWriter
	st         *pngStripeState
	width      int
	height     int
	writtenY   int
	colorType  byte
	bpp        int
	rowLen     int
	level      int
	adler      uint32
	hasPrev    bool
	closed     bool
	err        error
	prevSrcRow []byte
}

// pngScanResult 保存单遍像素分析所得的位深、透明性、灰度性与256色无损调色板查找表
type pngScanResult struct {
	colorType byte
	bitDepth  byte
	bpp       int
	palCount  int
	trnsCount int
	palRGB    [256 * 3]byte
	palAlpha  [256]byte
	hashKeys  [pngPalHashSize]uint32
	hashVals  [pngPalHashSize]uint16
}

// pngBandPixBucket 保存单个条带像素尺寸档位的有界复用栈
type pngBandPixBucket struct {
	mu      sync.Mutex
	entries []*[]byte
}

// pngBandPixBucketPool 按尺寸分档、单桶上限与总字节上限管理并发条带像素缓冲
type pngBandPixBucketPool struct {
	buckets    [6]pngBandPixBucket
	totalBytes atomic.Int64
}

// pngStripePool、pngBandPixPool、pngIDATPool与unpremulRecip分别池化条带状态、并发条带像素、流式IDAT缓冲并预建精确反预乘倒数表
var (
	pngBandPixTierSizes = [6]int{
		256 << 10,
		512 << 10,
		1 << 20,
		2 << 20,
		4 << 20,
		8 << 20,
	}
	pngBandPixTierCaps = [6]int{16, 16, 16, 8, 4, 2}
	pngStripePool      sync.Pool
	pngBandPixPool     pngBandPixBucketPool
	pngIDATPool        = sync.Pool{
		New: func() any {
			return &pngIDATWriter{}
		},
	}
	unpremulRecip [256]uint32
)

// init 预建256项精确反预乘乘法右移查找表
func init() {
	for a := 1; a <= 254; a++ {
		unpremulRecip[a] = (0xffff<<16 + uint32(a) - 1) / uint32(a)
	}
}

// NewPNGEncoder 创建可跨多页复用的无损PNG编码器实例
// 返回: *PNGEncoder 编码器实例
func NewPNGEncoder() *PNGEncoder {
	return &PNGEncoder{}
}

// Encode 按标准RFC 1950/1951/2083无损编码PNG图像并复用内部压缩器与行缓冲
// 入参: w 输出流, img 源图像, opts 编码选项
// 返回: error 编码或写入错误
func (e *PNGEncoder) Encode(w io.Writer, img image.Image, opts PNGEncodeOptions) error {
	return e.EncodeContext(context.Background(), w, img, opts)
}

// EncodeContext 按标准RFC 1950/1951/2083无损编码PNG图像、响应Context取消并复用内部工作状态
// 入参: ctx 取消Context, w 输出流, img 源图像, opts 编码选项
// 返回: error 编码、写入或取消错误
func (e *PNGEncoder) EncodeContext(ctx context.Context, w io.Writer, img image.Image, opts PNGEncodeOptions) error {
	opts.Encoder = e
	return EncodePNGContext(ctx, w, img, opts)
}

// NewPNGStreamEncoder 创建支持按行或分带流式写出标准无损PNG图像的流式编码器
// 入参: w 目标输出流, opts 流式编码配置
// 返回: *PNGStreamEncoder 流式编码器, error 参数或写入错误
func NewPNGStreamEncoder(w io.Writer, opts PNGStreamOptions) (*PNGStreamEncoder, error) {
	if w == nil || opts.Width <= 0 || opts.Height <= 0 {
		return nil, ErrInvalid
	}
	level := normalizePNGLevel(opts.CompressionLevel)
	var colorType byte
	var bpp int
	switch {
	case opts.Gray && opts.Opaque:
		colorType, bpp = 0, 1
	case opts.Gray:
		colorType, bpp = 4, 2
	case opts.Opaque:
		colorType, bpp = 2, 3
	default:
		colorType, bpp = 6, 4
	}
	if err := writePNGSignatureAndIHDR(w, opts.Width, opts.Height, 8, colorType, opts.TextChunks); err != nil {
		return nil, err
	}
	iw := acquirePNGIDATWriter(w)
	zlibHdr := pngZlibHeader(level)
	if _, err := iw.Write(zlibHdr[:]); err != nil {
		releasePNGIDATWriter(iw)
		return nil, err
	}
	st := opts.Encoder.acquire(level, iw)
	rowLen := opts.Width * bpp
	needPack := !(colorType == 2 && level <= 5)
	st.ensureWorkBuffers(rowLen, level, needPack)
	return &PNGStreamEncoder{
		dst:       w,
		enc:       opts.Encoder,
		iw:        iw,
		st:        st,
		width:     opts.Width,
		height:    opts.Height,
		colorType: colorType,
		bpp:       bpp,
		rowLen:    rowLen,
		level:     level,
		adler:     1,
	}, nil
}

// WriteSurfaceBand 将单个水平条带Surface顺序编码写入PNG流
// 入参: ctx 取消Context, band 水平条带像素表面
// 返回: error 编码、写入或取消错误
func (e *PNGStreamEncoder) WriteSurfaceBand(ctx context.Context, band *Surface) error {
	if e == nil || e.closed || band == nil || !band.valid() || band.Width != e.width {
		return ErrInvalid
	}
	if band.Format == PixelRGBA8Premul {
		return e.WriteRGBARows(ctx, band.Data, band.Stride, band.Height, true)
	}
	if band.Format == PixelGray8 && e.colorType == 0 {
		return e.writePackedRows(ctx, band.Data, band.Stride, band.Height)
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if e.writtenY+band.Height > e.height {
		return ErrInvalid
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
			if pm.A <= 0 {
				rowBuf[o], rowBuf[o+1], rowBuf[o+2], rowBuf[o+3] = 0, 0, 0, 0
			} else {
				inv := 255.0 / float64(pm.A)
				rowBuf[o] = clampByte(float64(pm.R) * inv)
				rowBuf[o+1] = clampByte(float64(pm.G) * inv)
				rowBuf[o+2] = clampByte(float64(pm.B) * inv)
				rowBuf[o+3] = clampByte(float64(pm.A) * 255.0)
			}
		}
		if err := e.WriteRGBARows(ctx, rowBuf, e.width*4, 1, false); err != nil {
			return err
		}
	}
	return nil
}

// WriteRGBARows 将连续RGBA或NRGBA像素行流式打包、滤波并压缩写入PNG流
// 入参: ctx 取消Context, pix 像素缓冲起始切片, stride 行字节跨度, rows 行数, premul 源像素是否为预乘Alpha
// 返回: error 编码、写入或取消错误
func (e *PNGStreamEncoder) WriteRGBARows(ctx context.Context, pix []byte, stride, rows int, premul bool) error {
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
	if e.writtenY+rows > e.height {
		return ErrInvalid
	}
	srcRowBytes := e.width * 4
	if !validImagePixBuffer(pix, 0, stride, srcRowBytes, rows) {
		return ErrInvalid
	}
	st := e.st
	if cap(e.prevSrcRow) < srcRowBytes {
		e.prevSrcRow = make([]byte, srcRowBytes)
	}
	prevSrc := e.prevSrcRow[:srcRowBytes]
	if e.colorType == 2 && e.level <= 5 {
		for y := range rows {
			if y&31 == 0 {
				if err := ctx.Err(); err != nil {
					e.err = err
					return err
				}
			}
			curSrc := pix[y*stride : y*stride+srcRowBytes]
			if e.hasPrev && bytes.Equal(curSrc, prevSrc) {
				if err := e.flushBatch(); err != nil {
					return err
				}
				if err := st.fw.writeZeroUpRow(e.rowLen); err != nil {
					e.err = err
					return err
				}
				e.adler = pngAdler32UpdateZeroUpRow(e.adler, e.rowLen)
				e.writtenY++
				continue
			}
			if len(st.batch)+e.rowLen+1 > cap(st.batch) {
				if err := e.flushBatch(); err != nil {
					return err
				}
			}
			pos := len(st.batch)
			st.batch = st.batch[:pos+e.rowLen+1]
			var pRow []byte
			if e.hasPrev {
				pRow = prevSrc
			}
			e.adler = filterPackOpaqueRGBAdler(curSrc, pRow, st.batch[pos:], e.adler, e.level >= 6)
			copy(prevSrc, curSrc)
			e.hasPrev = true
			e.writtenY++
		}
		return nil
	}
	raw := st.raw[:e.rowLen]
	prev := st.prev[:e.rowLen]
	for y := range rows {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				e.err = err
				return err
			}
		}
		curSrc := pix[y*stride : y*stride+srcRowBytes]
		if e.hasPrev && bytes.Equal(curSrc, prevSrc) {
			if err := e.flushBatch(); err != nil {
				return err
			}
			if err := st.fw.writeZeroUpRow(e.rowLen); err != nil {
				e.err = err
				return err
			}
			e.adler = pngAdler32UpdateZeroUpRow(e.adler, e.rowLen)
			e.writtenY++
			continue
		}
		packPNGRow(raw, curSrc, e.colorType, premul, nil)
		if err := e.emitPackedRow(raw, prev); err != nil {
			return err
		}
		raw, prev = prev, raw
		copy(prevSrc, curSrc)
		e.hasPrev = true
		e.writtenY++
	}
	st.raw, st.prev = raw, prev
	return nil
}

// Close 结束流式PNG编码，写出DEFLATE终结块、Adler-32、末IDAT与IEND并归还池化资源
// 返回: error 编码或写入错误
func (e *PNGStreamEncoder) Close() error {
	if e == nil || e.closed {
		return nil
	}
	e.closed = true
	defer func() {
		if e.st != nil {
			e.enc.release(e.st)
			e.st = nil
		}
		if e.iw != nil {
			releasePNGIDATWriter(e.iw)
			e.iw = nil
		}
	}()
	if e.err != nil {
		return e.err
	}
	if e.writtenY != e.height {
		return ErrInvalid
	}
	if err := e.flushBatch(); err != nil {
		return err
	}
	if err := e.st.fw.close(); err != nil {
		return err
	}
	var adlerBuf [4]byte
	binary.BigEndian.PutUint32(adlerBuf[:], e.adler)
	if _, err := e.iw.Write(adlerBuf[:]); err != nil {
		return err
	}
	if err := e.iw.flush(); err != nil {
		return err
	}
	iend := [12]byte{0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82}
	_, err := e.dst.Write(iend[:])
	return err
}

// EncodePNG 按标准RFC 1950/1951/2083无损编码PNG图像
// 入参: w 输出流, img 源图像, opts 编码选项
// 返回: error 编码或写入错误
func EncodePNG(w io.Writer, img image.Image, opts PNGEncodeOptions) error {
	return EncodePNGContext(context.Background(), w, img, opts)
}

// EncodePNGContext 按标准RFC 1950/1951/2083无损编码PNG图像并响应Context取消
// 自动执行单遍透明/灰度/调色板无损分析并保留16-bit源图原生位深
// 入参: ctx 取消Context, w 输出流, img 源图像, opts 编码选项
// 返回: error 编码、写入或取消错误
func EncodePNGContext(ctx context.Context, w io.Writer, img image.Image, opts PNGEncodeOptions) error {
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
	if width <= 0 || height <= 0 {
		return ErrInvalid
	}
	var pix []byte
	var stride int
	var premul bool
	var directPacked bool
	var packed1Bit bool
	var packed1BitInv bool
	var scan pngScanResult
	switch src := img.(type) {
	case *image.RGBA:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width*4, height) {
			return ErrInvalid
		}
		pix = src.Pix[off:]
		stride = src.Stride
		premul = true
		scan = scanPNGImageInfo(pix, width, height, stride, true, opts.KnownOpaque)
	case *image.NRGBA:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width*4, height) {
			return ErrInvalid
		}
		pix = src.Pix[off:]
		stride = src.Stride
		premul = false
		scan = scanPNGImageInfo(pix, width, height, stride, false, opts.KnownOpaque)
	case *image.Gray:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width, height) {
			return ErrInvalid
		}
		pix = src.Pix[off:]
		stride = src.Stride
		directPacked = true
		scan.colorType = 0
		scan.bitDepth = 8
		scan.bpp = 1
	case *image.Paletted:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width, height) {
			return ErrInvalid
		}
		if len(src.Palette) == 0 || len(src.Palette) > 256 {
			return encodePNGFallback(w, img, opts.TextChunks)
		}
		pix = src.Pix[off:]
		stride = src.Stride
		directPacked = true
		scan.colorType = 3
		scan.bitDepth = 8
		scan.bpp = 1
		scan.palCount = len(src.Palette)
		for i, c := range src.Palette {
			nc := color.NRGBAModel.Convert(c).(color.NRGBA)
			scan.palRGB[i*3] = nc.R
			scan.palRGB[i*3+1] = nc.G
			scan.palRGB[i*3+2] = nc.B
			scan.palAlpha[i] = nc.A
			if nc.A < 255 {
				scan.trnsCount = i + 1
			}
		}
	case packed1BitImage:
		rowBytes := (width-1)/8 + 1
		p, st, inv := src.Packed1Bit()
		if p == nil || st < rowBytes || height > len(p)/st {
			return encodePNGFallback(w, img, opts.TextChunks)
		}
		pix = p
		stride = st
		packed1Bit = true
		packed1BitInv = inv
		scan.colorType = 0
		scan.bitDepth = 1
		scan.bpp = 1
	default:
		return encodePNGFallback(w, img, opts.TextChunks)
	}
	if scan.bitDepth == 0 {
		scan.bitDepth = 8
	}
	bpp := scan.bpp
	colorType := scan.colorType
	rowLen := width * bpp
	if scan.bitDepth == 1 {
		rowLen = (width-1)/8 + 1
	} else if scan.bitDepth < 8 {
		rowLen = (width-1)/(8/int(scan.bitDepth)) + 1
	}
	level := normalizePNGLevel(opts.CompressionLevel)
	workers := opts.Workers
	if workers <= 0 {
		workers = min(8, runtime.GOMAXPROCS(0))
	}
	maxWorkersByBytes := max(1, (height*(rowLen+1))/(256<<10))
	if workers > maxWorkersByBytes {
		workers = maxWorkersByBytes
	}
	if workers > height/64 {
		workers = max(1, height/64)
	}
	if err := writePNGSignatureAndIHDR(w, width, height, scan.bitDepth, scan.colorType, opts.TextChunks); err != nil {
		return err
	}
	if scan.colorType == 3 {
		if err := writePNGChunk(w, "PLTE", scan.palRGB[:scan.palCount*3]); err != nil {
			return err
		}
		if scan.trnsCount > 0 {
			if err := writePNGChunk(w, "tRNS", scan.palAlpha[:scan.trnsCount]); err != nil {
				return err
			}
		}
	}
	zlibHdr := pngZlibHeader(level)
	iw := acquirePNGIDATWriter(w)
	defer releasePNGIDATWriter(iw)
	if _, err := iw.Write(zlibHdr[:]); err != nil {
		return err
	}
	enc := opts.Encoder
	tryPaeth := level >= 6
	srcRowBytes := width * 4
	if directPacked {
		srcRowBytes = rowLen
	}
	tailMask := byte(0xFF)
	if rem := width & 7; rem != 0 {
		tailMask = byte(0xFF << (8 - uint(rem)))
	}
	scanPtr := &scan
	encodeStripe := func(runCtx context.Context, dst io.Writer, startY, endY int, isLast bool) (*pngStripeState, uint32, int64, error) {
		st := enc.acquire(level, dst)
		if dst == nil {
			est := (endY - startY) * rowLen / 8
			if est > 0 && st.buf.Cap() < est {
				st.buf.Grow(est)
			}
		}
		fusedOpaqueRGB := !directPacked && colorType == 2 && level <= 5
		bufLevel := level
		needPack := !directPacked && !fusedOpaqueRGB
		if packed1Bit {
			bufLevel = 1
			needPack = packed1BitInv || tailMask != 0xFF
		}
		st.ensureWorkBuffers(rowLen, bufLevel, needPack)
		flushBatch := func() error {
			if len(st.batch) == 0 {
				return nil
			}
			_, err := st.fw.write(st.batch)
			st.batch = st.batch[:0]
			return err
		}
		adler := uint32(1)
		var rawBytes int64
		if packed1Bit {
			if !needPack {
				var prevSrc []byte
				hasPrev := false
				if startY > 0 {
					prevSrc = pix[(startY-1)*stride : (startY-1)*stride+rowLen]
					hasPrev = true
				}
				for y := startY; y < endY; y++ {
					if (y-startY)&63 == 0 {
						if err := runCtx.Err(); err != nil {
							return st, 0, 0, err
						}
					}
					curSrc := pix[y*stride : y*stride+rowLen]
					if hasPrev && bytes.Equal(curSrc, prevSrc) {
						if err := flushBatch(); err != nil {
							return st, 0, 0, err
						}
						if err := st.fw.writeZeroUpRow(rowLen); err != nil {
							return st, 0, 0, err
						}
						adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
						rawBytes += int64(rowLen + 1)
						prevSrc = curSrc
						continue
					}
					if len(st.batch)+rowLen+1 > cap(st.batch) {
						if err := flushBatch(); err != nil {
							return st, 0, 0, err
						}
					}
					pos := len(st.batch)
					st.batch = st.batch[:pos+rowLen+1]
					rowOut := st.batch[pos:]
					rowOut[0] = 0
					copy(rowOut[1:], curSrc)
					adler = pngAdler32Update(adler, rowOut)
					rawBytes += int64(rowLen + 1)
					prevSrc = curSrc
					hasPrev = true
				}
			} else {
				raw := st.raw[:rowLen]
				prev := st.prev[:rowLen]
				hasPrev := false
				if startY > 0 {
					normalizePacked1BitRow(prev, pix[(startY-1)*stride:(startY-1)*stride+rowLen], packed1BitInv, tailMask)
					hasPrev = true
				}
				for y := startY; y < endY; y++ {
					if (y-startY)&63 == 0 {
						if err := runCtx.Err(); err != nil {
							return st, 0, 0, err
						}
					}
					normalizePacked1BitRow(raw, pix[y*stride:y*stride+rowLen], packed1BitInv, tailMask)
					if hasPrev && bytes.Equal(raw, prev) {
						if err := flushBatch(); err != nil {
							return st, 0, 0, err
						}
						if err := st.fw.writeZeroUpRow(rowLen); err != nil {
							return st, 0, 0, err
						}
						adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
						rawBytes += int64(rowLen + 1)
						continue
					}
					if len(st.batch)+rowLen+1 > cap(st.batch) {
						if err := flushBatch(); err != nil {
							return st, 0, 0, err
						}
					}
					pos := len(st.batch)
					st.batch = st.batch[:pos+rowLen+1]
					rowOut := st.batch[pos:]
					rowOut[0] = 0
					copy(rowOut[1:], raw)
					adler = pngAdler32Update(adler, rowOut)
					rawBytes += int64(rowLen + 1)
					raw, prev = prev, raw
					hasPrev = true
				}
				st.raw, st.prev = raw, prev
			}
		} else if directPacked {
			var prevSrc []byte
			hasPrev := false
			if startY > 0 {
				prevSrc = pix[(startY-1)*stride : (startY-1)*stride+rowLen]
				hasPrev = true
			}
			for y := startY; y < endY; y++ {
				if (y-startY)&63 == 0 {
					if err := runCtx.Err(); err != nil {
						return st, 0, 0, err
					}
				}
				curSrc := pix[y*stride : y*stride+rowLen]
				if hasPrev && bytes.Equal(curSrc, prevSrc) {
					if err := flushBatch(); err != nil {
						return st, 0, 0, err
					}
					if err := st.fw.writeZeroUpRow(rowLen); err != nil {
						return st, 0, 0, err
					}
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					rawBytes += int64(rowLen + 1)
					prevSrc = curSrc
					continue
				}
				if len(st.batch)+rowLen+1 > cap(st.batch) {
					if err := flushBatch(); err != nil {
						return st, 0, 0, err
					}
				}
				var pSlice []byte
				if hasPrev {
					pSlice = prevSrc
				}
				if level <= 5 {
					pos := len(st.batch)
					st.batch = st.batch[:pos+rowLen+1]
					rowOut := st.batch[pos:]
					filterPNGRowFast(curSrc, pSlice, rowOut, bpp, colorType, tryPaeth)
					adler = pngAdler32Update(adler, rowOut)
				} else {
					filtered := filterPNGRowBest(curSrc, pSlice, bpp, colorType, &st.cand)
					adler = pngAdler32Update(adler, filtered)
					st.batch = append(st.batch, filtered...)
				}
				rawBytes += int64(rowLen + 1)
				prevSrc = curSrc
				hasPrev = true
			}
		} else if fusedOpaqueRGB {
			var prevSrc []byte
			hasPrev := false
			if startY > 0 {
				prevSrc = pix[(startY-1)*stride : (startY-1)*stride+srcRowBytes]
				hasPrev = true
			}
			for y := startY; y < endY; y++ {
				if (y-startY)&63 == 0 {
					if err := runCtx.Err(); err != nil {
						return st, 0, 0, err
					}
				}
				curSrc := pix[y*stride : y*stride+srcRowBytes]
				if hasPrev && bytes.Equal(curSrc, prevSrc) {
					if err := flushBatch(); err != nil {
						return st, 0, 0, err
					}
					if err := st.fw.writeZeroUpRow(rowLen); err != nil {
						return st, 0, 0, err
					}
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					rawBytes += int64(rowLen + 1)
					prevSrc = curSrc
					continue
				}
				if len(st.batch)+rowLen+1 > cap(st.batch) {
					if err := flushBatch(); err != nil {
						return st, 0, 0, err
					}
				}
				pos := len(st.batch)
				st.batch = st.batch[:pos+rowLen+1]
				var pRow []byte
				if hasPrev {
					pRow = prevSrc
				}
				adler = filterPackOpaqueRGBAdler(curSrc, pRow, st.batch[pos:], adler, tryPaeth)
				rawBytes += int64(rowLen + 1)
				prevSrc = curSrc
				hasPrev = true
			}
		} else {
			raw := st.raw[:rowLen]
			prev := st.prev[:rowLen]
			var prevSrc []byte
			hasPrev := false
			if startY > 0 {
				prevSrc = pix[(startY-1)*stride : (startY-1)*stride+srcRowBytes]
				packPNGRow(prev, prevSrc, colorType, premul, scanPtr)
				hasPrev = true
			}
			for y := startY; y < endY; y++ {
				if (y-startY)&63 == 0 {
					if err := runCtx.Err(); err != nil {
						return st, 0, 0, err
					}
				}
				curSrc := pix[y*stride : y*stride+srcRowBytes]
				if hasPrev && bytes.Equal(curSrc, prevSrc) {
					if err := flushBatch(); err != nil {
						return st, 0, 0, err
					}
					if err := st.fw.writeZeroUpRow(rowLen); err != nil {
						return st, 0, 0, err
					}
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					rawBytes += int64(rowLen + 1)
					prevSrc = curSrc
					continue
				}
				packPNGRow(raw, curSrc, colorType, premul, scanPtr)
				if len(st.batch)+rowLen+1 > cap(st.batch) {
					if err := flushBatch(); err != nil {
						return st, 0, 0, err
					}
				}
				var pSlice []byte
				if hasPrev {
					pSlice = prev
				}
				if level <= 5 {
					pos := len(st.batch)
					st.batch = st.batch[:pos+rowLen+1]
					rowOut := st.batch[pos:]
					filterPNGRowFast(raw, pSlice, rowOut, bpp, colorType, tryPaeth)
					adler = pngAdler32Update(adler, rowOut)
				} else {
					filtered := filterPNGRowBest(raw, pSlice, bpp, colorType, &st.cand)
					adler = pngAdler32Update(adler, filtered)
					st.batch = append(st.batch, filtered...)
				}
				rawBytes += int64(rowLen + 1)
				raw, prev = prev, raw
				prevSrc = curSrc
				hasPrev = true
			}
			st.raw, st.prev = raw, prev
		}
		if err := flushBatch(); err != nil {
			return st, 0, 0, err
		}
		if isLast {
			if err := st.fw.close(); err != nil {
				return st, 0, 0, err
			}
		} else {
			if err := st.fw.flush(); err != nil {
				return st, 0, 0, err
			}
		}
		return st, adler, rawBytes, nil
	}
	var combinedAdler uint32
	if workers == 1 {
		st, adler, _, err := encodeStripe(ctx, iw, 0, height, true)
		enc.release(st)
		if err != nil {
			return err
		}
		combinedAdler = adler
	} else {
		type stripeResult struct {
			state  *pngStripeState
			adler  uint32
			rawLen int64
			err    error
		}
		stripeCtx, cancel := context.WithCancel(ctx)
		defer cancel()
		doneCh := make([]chan stripeResult, workers)
		for wi := range workers {
			doneCh[wi] = make(chan stripeResult, 1)
			y0 := wi * height / workers
			y1 := (wi + 1) * height / workers
			isLast := wi == workers-1
			go func(idx, startY, endY int, last bool) {
				st, adler, rawLen, err := encodeStripe(stripeCtx, nil, startY, endY, last)
				doneCh[idx] <- stripeResult{state: st, adler: adler, rawLen: rawLen, err: err}
			}(wi, y0, y1, isLast)
		}
		var firstErr error
		for wi := range workers {
			res := <-doneCh[wi]
			if firstErr != nil {
				enc.release(res.state)
				continue
			}
			if res.err != nil {
				firstErr = res.err
				cancel()
				enc.release(res.state)
				continue
			}
			if _, err := iw.Write(res.state.buf.Bytes()); err != nil {
				firstErr = err
				cancel()
				enc.release(res.state)
				continue
			}
			if wi == 0 {
				combinedAdler = res.adler
			} else {
				combinedAdler = pngAdler32Combine(combinedAdler, res.adler, res.rawLen)
			}
			enc.release(res.state)
		}
		if firstErr != nil {
			return firstErr
		}
	}
	var adlerBuf [4]byte
	binary.BigEndian.PutUint32(adlerBuf[:], combinedAdler)
	if _, err := iw.Write(adlerBuf[:]); err != nil {
		return err
	}
	if err := iw.flush(); err != nil {
		return err
	}
	iend := [12]byte{0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82}
	_, err := w.Write(iend[:])
	return err
}

// acquire 从编码器持久空闲槽或全局池借用条带工作状态并绑定目标流与压缩级别
// 入参: level 压缩级别, dst 压缩器输出目标（为nil时写入st.buf）
// 返回: *pngStripeState 条带状态
func (e *PNGEncoder) acquire(level int, dst io.Writer) *pngStripeState {
	var st *pngStripeState
	if e != nil {
		e.mu.Lock()
		if n := len(e.slots); n > 0 {
			st = e.slots[n-1]
			e.slots[n-1] = nil
			e.slots = e.slots[:n-1]
		}
		e.mu.Unlock()
	} else if v := pngStripePool.Get(); v != nil {
		st = v.(*pngStripeState)
	}
	if st == nil {
		st = &pngStripeState{
			batch: make([]byte, 0, pngBatchBufSize),
		}
	}
	st.buf.Reset()
	st.batch = st.batch[:0]
	if dst == nil {
		dst = &st.buf
	}
	if st.fw == nil {
		st.fw = acquirePNGFlateWriter(dst, level)
	} else {
		st.fw.setLevel(level)
		st.fw.reset(dst)
	}
	return st
}

// release 将条带工作状态归还编码器或全局对象池，超大输出缓冲按上限截断释放
// 入参: st 条带状态
func (e *PNGEncoder) release(st *pngStripeState) {
	if st == nil {
		return
	}
	if st.buf.Cap() > pngEncoderMaxBufCap {
		st.buf = bytes.Buffer{}
	} else {
		st.buf.Reset()
	}
	if cap(st.batch) > pngEncoderMaxBufCap {
		st.batch = make([]byte, 0, pngBatchBufSize)
	} else {
		st.batch = st.batch[:0]
	}
	if cap(st.raw) > pngEncoderMaxBufCap {
		st.raw = nil
	}
	if cap(st.prev) > pngEncoderMaxBufCap {
		st.prev = nil
	}
	for i := range st.cand {
		if cap(st.cand[i]) > pngEncoderMaxBufCap {
			st.cand[i] = nil
		}
	}
	if e != nil {
		if st.fw != nil {
			st.fw.reset(io.Discard)
		}
		e.mu.Lock()
		if len(e.slots) < pngEncoderMaxSlots {
			e.slots = append(e.slots, st)
			e.mu.Unlock()
			return
		}
		e.mu.Unlock()
	}
	if st.fw != nil {
		releasePNGFlateWriter(st.fw)
		st.fw = nil
	}
	pngStripePool.Put(st)
}

// ensureWorkBuffers 按目标模式与压缩级别按需确保条带批缓冲、行缓冲与5路滤波候选缓冲
// 入参: rowLen 每行原始像素字节数, level 压缩级别, needPack 是否需要中间打包行缓冲
func (st *pngStripeState) ensureWorkBuffers(rowLen, level int, needPack bool) {
	needBatch := max(pngBatchBufSize, (rowLen+1)*2)
	if cap(st.batch) < needBatch {
		st.batch = make([]byte, 0, needBatch)
	}
	if needPack {
		if cap(st.raw) < rowLen {
			st.raw = make([]byte, rowLen)
		}
		if cap(st.prev) < rowLen {
			st.prev = make([]byte, rowLen)
		}
	}
	if level >= 6 {
		needCand := rowLen + 1
		for i := range st.cand {
			if cap(st.cand[i]) < needCand {
				st.cand[i] = make([]byte, needCand)
			}
		}
	}
}

// acquirePNGIDATWriter 从复用池借出流式IDAT写入器
// 入参: dst 目标输出流
// 返回: *pngIDATWriter IDAT写入器
func acquirePNGIDATWriter(dst io.Writer) *pngIDATWriter {
	iw := pngIDATPool.Get().(*pngIDATWriter)
	iw.dst = dst
	iw.n = 0
	return iw
}

// releasePNGIDATWriter 归还流式IDAT写入器至对象池
// 入参: iw IDAT写入器
func releasePNGIDATWriter(iw *pngIDATWriter) {
	if iw == nil {
		return
	}
	iw.dst = nil
	iw.n = 0
	pngIDATPool.Put(iw)
}

// pngBandPixTier 返回满足n字节的最小分档索引与分档容量，超限返回-1
// 入参: n 所需字节数
// 返回: int 分档索引, int 分档容量
func pngBandPixTier(n int) (int, int) {
	if n <= 0 || n > pngBandPixMaxItemBytes {
		return -1, n
	}
	for i, capSize := range pngBandPixTierSizes {
		if n <= capSize {
			return i, capSize
		}
	}
	return -1, n
}

// acquireBandPix 优先从编码器本地复用槽借用至少n字节的并发条带像素缓冲，未绑定编码器时回退全局有界池
// 入参: n 所需最小字节数
// 返回: *[]byte 像素缓冲指针
func (e *PNGEncoder) acquireBandPix(n int) *[]byte {
	if e != nil && n > 0 && n <= pngBandPixMaxItemBytes {
		e.mu.Lock()
		bestIdx := -1
		for i, bp := range e.bandPix {
			if cap(*bp) >= n && (bestIdx < 0 || cap(*bp) < cap(*e.bandPix[bestIdx])) {
				bestIdx = i
			}
		}
		if bestIdx >= 0 {
			bp := e.bandPix[bestIdx]
			last := len(e.bandPix) - 1
			e.bandPix[bestIdx] = e.bandPix[last]
			e.bandPix[last] = nil
			e.bandPix = e.bandPix[:last]
			e.mu.Unlock()
			*bp = (*bp)[:n]
			return bp
		}
		e.mu.Unlock()
	}
	return acquirePNGBandPix(n)
}

// releaseBandPix 将并发条带像素缓冲优先归还编码器本地复用槽，满槽或超限时回退全局有界池
// 入参: bp 像素缓冲指针
func (e *PNGEncoder) releaseBandPix(bp *[]byte) {
	if bp == nil || cap(*bp) == 0 || cap(*bp) > pngBandPixMaxItemBytes {
		return
	}
	if e != nil {
		*bp = (*bp)[:0]
		e.mu.Lock()
		if len(e.bandPix) < pngEncoderMaxSlots {
			e.bandPix = append(e.bandPix, bp)
			e.mu.Unlock()
			return
		}
		e.mu.Unlock()
	}
	releasePNGBandPix(bp)
}

// acquirePNGBandPix 从尺寸分桶有界池借用至少n字节的并发条带像素缓冲
// 入参: n 所需最小字节数
// 返回: *[]byte 像素缓冲指针
func acquirePNGBandPix(n int) *[]byte {
	tier, allocCap := pngBandPixTier(n)
	if tier < 0 {
		b := make([]byte, n)
		return &b
	}
	bkt := &pngBandPixPool.buckets[tier]
	bkt.mu.Lock()
	var bp *[]byte
	if l := len(bkt.entries); l > 0 {
		bp = bkt.entries[l-1]
		bkt.entries[l-1] = nil
		bkt.entries = bkt.entries[:l-1]
	}
	bkt.mu.Unlock()
	if bp != nil {
		pngBandPixPool.totalBytes.Add(-int64(allocCap))
		*bp = (*bp)[:n]
		return bp
	}
	b := make([]byte, n, allocCap)
	return &b
}

// releasePNGBandPix 按分档与总字节上限归还并发条带像素缓冲，超限直接丢弃交由GC回收
// 入参: bp 像素缓冲指针
func releasePNGBandPix(bp *[]byte) {
	if bp == nil || cap(*bp) == 0 || cap(*bp) > pngBandPixMaxItemBytes {
		return
	}
	tier, allocCap := pngBandPixTier(cap(*bp))
	if tier < 0 || cap(*bp) != allocCap {
		return
	}
	maxCount := pngBandPixTierCaps[tier]
	bytesCap := int64(allocCap)
	for {
		cur := pngBandPixPool.totalBytes.Load()
		if cur+bytesCap > pngBandPixMaxTotalBytes {
			return
		}
		if pngBandPixPool.totalBytes.CompareAndSwap(cur, cur+bytesCap) {
			break
		}
	}
	*bp = (*bp)[:0]
	bkt := &pngBandPixPool.buckets[tier]
	bkt.mu.Lock()
	if len(bkt.entries) < maxCount {
		bkt.entries = append(bkt.entries, bp)
		bkt.mu.Unlock()
		return
	}
	bkt.mu.Unlock()
	pngBandPixPool.totalBytes.Add(-bytesCap)
}

// Write 将zlib字节追加到256KB流式缓冲，满块时立即写出标准IDAT数据块
// 入参: p 待写入字节切片
// 返回: int 写入字节数, error 写入错误
func (iw *pngIDATWriter) Write(p []byte) (int, error) {
	total := len(p)
	for len(p) > 0 {
		avail := len(iw.buf) - iw.n
		if len(p) < avail {
			copy(iw.buf[iw.n:], p)
			iw.n += len(p)
			return total, nil
		}
		if iw.n == 0 && len(p) >= len(iw.buf) {
			if err := writePNGChunk(iw.dst, "IDAT", p[:len(iw.buf)]); err != nil {
				return total - len(p), err
			}
			p = p[len(iw.buf):]
			continue
		}
		copy(iw.buf[iw.n:], p[:avail])
		iw.n = len(iw.buf)
		p = p[avail:]
		if err := iw.flush(); err != nil {
			return total - len(p), err
		}
	}
	return total, nil
}

// flush 将缓冲内累积数据写出为单个标准IDAT数据块
// 返回: error 写入错误
func (iw *pngIDATWriter) flush() error {
	if iw.n == 0 {
		return nil
	}
	err := writePNGChunk(iw.dst, "IDAT", iw.buf[:iw.n])
	iw.n = 0
	return err
}

// normalizePNGLevel 将用户压缩级别规范至[1..9]，非正值默认取级别5
// 入参: level 原始压缩级别
// 返回: int 规范压缩级别
func normalizePNGLevel(level int) int {
	if level <= 0 {
		return 5
	}
	if level > 9 {
		return 9
	}
	return level
}

// writePNGSignatureAndIHDR 写出标准RFC 2083 PNG签名、指定位深IHDR与可选tEXt元数据块
// 入参: w 输出流, width 宽度, height 高度, bitDepth 位深(1/2/4/8), colorType 颜色类型, chunks 可选文本块
// 返回: error 写入错误
func writePNGSignatureAndIHDR(w io.Writer, width, height int, bitDepth, colorType byte, chunks []PNGTextChunk) error {
	var hdr [8 + 25]byte
	copy(hdr[:8], "\x89PNG\r\n\x1a\n")
	binary.BigEndian.PutUint32(hdr[8:12], 13)
	copy(hdr[12:16], "IHDR")
	binary.BigEndian.PutUint32(hdr[16:20], uint32(width))
	binary.BigEndian.PutUint32(hdr[20:24], uint32(height))
	hdr[24] = bitDepth
	hdr[25] = colorType
	binary.BigEndian.PutUint32(hdr[29:33], crc32.ChecksumIEEE(hdr[12:29]))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	if len(chunks) > 0 {
		return writePNGTextChunks(w, chunks)
	}
	return nil
}

// writePackedRows 直接写入与目标colorType逐字节一致的紧凑扫描行
// 入参: ctx 取消Context, pix 源行字节切片, stride 行跨度, rows 行数
// 返回: error 编码、写入或取消错误
func (e *PNGStreamEncoder) writePackedRows(ctx context.Context, pix []byte, stride, rows int) error {
	if rows == 0 {
		return nil
	}
	if e.err != nil {
		return e.err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if e.writtenY+rows > e.height || !validImagePixBuffer(pix, 0, stride, e.rowLen, rows) {
		return ErrInvalid
	}
	st := e.st
	prev := st.prev[:e.rowLen]
	for y := range rows {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				e.err = err
				return err
			}
		}
		cur := pix[y*stride : y*stride+e.rowLen]
		if e.hasPrev && bytes.Equal(cur, prev) {
			if err := e.flushBatch(); err != nil {
				return err
			}
			if err := st.fw.writeZeroUpRow(e.rowLen); err != nil {
				e.err = err
				return err
			}
			e.adler = pngAdler32UpdateZeroUpRow(e.adler, e.rowLen)
			e.writtenY++
			continue
		}
		if err := e.emitPackedRow(cur, prev); err != nil {
			return err
		}
		copy(prev, cur)
		e.hasPrev = true
		e.writtenY++
	}
	return nil
}

// emitPackedRow 对单行已打包像素按压缩档位执行快速或全5路滤波择优、Adler-32更新并写入批缓冲
// 入参: raw 当前打包行, prev 上一打包行
// 返回: error 写入错误
func (e *PNGStreamEncoder) emitPackedRow(raw, prev []byte) error {
	st := e.st
	var pSlice []byte
	if e.hasPrev {
		pSlice = prev
	}
	if len(st.batch)+e.rowLen+1 > cap(st.batch) {
		if err := e.flushBatch(); err != nil {
			return err
		}
	}
	if e.level <= 5 {
		pos := len(st.batch)
		st.batch = st.batch[:pos+e.rowLen+1]
		rowOut := st.batch[pos:]
		filterPNGRowFast(raw, pSlice, rowOut, e.bpp, e.colorType, e.level >= 5)
		e.adler = pngAdler32Update(e.adler, rowOut)
		return nil
	}
	filtered := filterPNGRowBest(raw, pSlice, e.bpp, e.colorType, &st.cand)
	e.adler = pngAdler32Update(e.adler, filtered)
	st.batch = append(st.batch, filtered...)
	return nil
}

// flushBatch 将当前累积的已滤波扫描行批量送入DEFLATE流
// 返回: error 写入错误
func (e *PNGStreamEncoder) flushBatch() error {
	if len(e.st.batch) == 0 {
		return nil
	}
	_, err := e.st.fw.write(e.st.batch)
	e.st.batch = e.st.batch[:0]
	if err != nil {
		e.err = err
	}
	return err
}

// encodePNGFallback 对16-bit图像与其他非8位平面图像保留原生位深执行标准PNG编码并支持插入tEXt元数据块
// 入参: w 输出流, img 源图像, chunks 可选文本块
// 返回: error 编码或写入错误
func encodePNGFallback(w io.Writer, img image.Image, chunks []PNGTextChunk) error {
	if len(chunks) == 0 {
		return png.Encode(w, img)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return err
	}
	raw := buf.Bytes()
	if len(raw) < 33 {
		_, err := w.Write(raw)
		return err
	}
	if _, err := w.Write(raw[:33]); err != nil {
		return err
	}
	if err := writePNGTextChunks(w, chunks); err != nil {
		return err
	}
	_, err := w.Write(raw[33:])
	return err
}

// pngUnpremulKey 将单像素RGBA或NRGBA转为与PNG无损输出逐字节一致的打包非预乘uint32键
// 入参: r 红, g 绿, b 蓝, a 透明度, premul 是否为预乘像素
// 返回: uint32 打包非预乘RGBA键
func pngUnpremulKey(r, g, b, a byte, premul bool) uint32 {
	if !premul || a == 255 {
		return uint32(r) | uint32(g)<<8 | uint32(b)<<16 | uint32(a)<<24
	}
	if a == 0 {
		return 0
	}
	rec := unpremulRecip[a]
	if r > a {
		r = a
	}
	if g > a {
		g = a
	}
	if b > a {
		b = a
	}
	nr := (uint32(r) * rec) >> 24
	ng := (uint32(g) * rec) >> 24
	nb := (uint32(b) * rec) >> 24
	return nr | ng<<8 | nb<<16 | uint32(a)<<24
}

// pngImageOpaqueFrom 从指定行起按8像素uint64并行展开高速检查RGBA或NRGBA图像剩余区域是否全不透明
// 入参: pix 像素切片, width 宽度, height 高度, stride 行字节跨度, startY 起始行号
// 返回: bool 是否剩余像素Alpha均为255
func pngImageOpaqueFrom(pix []byte, width, height, stride, startY int) bool {
	rowBytes := width * 4
	const alphaMask64 = uint64(0xFF000000FF000000)
	for y := startY; y < height; y++ {
		row := pix[y*stride : y*stride+rowBytes]
		i := 0
		for ; i+32 <= rowBytes; i += 32 {
			a := binary.LittleEndian.Uint64(row[i:]) &
				binary.LittleEndian.Uint64(row[i+8:]) &
				binary.LittleEndian.Uint64(row[i+16:]) &
				binary.LittleEndian.Uint64(row[i+24:])
			if a&alphaMask64 != alphaMask64 {
				return false
			}
		}
		for ; i+8 <= rowBytes; i += 8 {
			if binary.LittleEndian.Uint64(row[i:])&alphaMask64 != alphaMask64 {
				return false
			}
		}
		for ; i < rowBytes; i += 4 {
			if row[i+3] != 255 {
				return false
			}
		}
	}
	return true
}

// scanPNGImageInfo 单遍融合扫描RGBA或NRGBA源图同时判定不透明、纯灰度与256色无损调色板(自动选1/2/4/8位深)
// 入参: pix 像素切片, width 宽度, height 高度, stride 行字节跨度, premul 是否预乘, knownOpaque 调用方是否确认全不透明
// 返回: pngScanResult 无损颜色类型与可选调色板查找表
func scanPNGImageInfo(pix []byte, width, height, stride int, premul, knownOpaque bool) pngScanResult {
	opaque := true
	gray := true
	tooMany := false
	var keys [pngPalHashSize]uint32
	var vals [pngPalHashSize]uint16
	type palEntry struct {
		color uint32
		freq  uint32
	}
	var colors [256]palEntry
	palCount := 0
	rowBytes := width * 4
	lastRaw := uint32(0)
	lastPair := uint64(0)
	lastIdx := -1
	hasLast := false
	for y := range height {
		row := pix[y*stride : y*stride+rowBytes]
		if y > 0 && bytes.Equal(row, pix[(y-1)*stride:(y-1)*stride+rowBytes]) {
			continue
		}
		for i := 0; i < rowBytes; {
			if hasLast {
				runStart := i
				for i+16 <= rowBytes && binary.LittleEndian.Uint64(row[i:]) == lastPair && binary.LittleEndian.Uint64(row[i+8:]) == lastPair {
					i += 16
				}
				for i+8 <= rowBytes && binary.LittleEndian.Uint64(row[i:]) == lastPair {
					i += 8
				}
				if i > runStart && lastIdx >= 0 && !tooMany {
					colors[lastIdx].freq += uint32((i - runStart) >> 2)
				}
				if i >= rowBytes {
					break
				}
			}
			raw := binary.LittleEndian.Uint32(row[i:])
			i += 4
			if hasLast && raw == lastRaw {
				if lastIdx >= 0 && !tooMany {
					colors[lastIdx].freq++
				}
				continue
			}
			lastRaw = raw
			lastPair = uint64(raw) | uint64(raw)<<32
			hasLast = true
			a := byte(raw >> 24)
			if !knownOpaque && a != 255 {
				opaque = false
			}
			var key uint32
			if !premul || a == 255 {
				key = raw
			} else {
				key = pngUnpremulKey(byte(raw), byte(raw>>8), byte(raw>>16), a, true)
			}
			if gray {
				r := byte(key)
				g := byte(key >> 8)
				b := byte(key >> 16)
				if r != g || g != b {
					gray = false
				}
			}
			if !tooMany {
				slot := ((key * 0x9e3779b1) >> 23) & pngPalHashMask
				for {
					v := vals[slot]
					if v == 0 {
						if palCount >= 256 {
							tooMany = true
							lastIdx = -1
						} else {
							colors[palCount] = palEntry{color: key, freq: 1}
							lastIdx = palCount
							palCount++
							vals[slot] = uint16(palCount)
							keys[slot] = key
						}
						break
					}
					if keys[slot] == key {
						idx := int(v - 1)
						colors[idx].freq++
						lastIdx = idx
						break
					}
					slot = (slot + 1) & pngPalHashMask
				}
			}
			if !gray && tooMany {
				if knownOpaque {
					return pngScanResult{colorType: 2, bitDepth: 8, bpp: 3}
				}
				if !opaque {
					return pngScanResult{colorType: 6, bitDepth: 8, bpp: 4}
				}
				if pngImageOpaqueFrom(pix, width, height, stride, y) {
					return pngScanResult{colorType: 2, bitDepth: 8, bpp: 3}
				}
				return pngScanResult{colorType: 6, bitDepth: 8, bpp: 4}
			}
		}
	}
	if gray && opaque {
		return pngScanResult{colorType: 0, bitDepth: 8, bpp: 1}
	}
	totalPixels := int64(width) * int64(height)
	fallbackBPP := int64(4)
	if opaque {
		fallbackBPP = 3
	}
	if !tooMany && palCount > 0 && int64(palCount)*3+16 < totalPixels*(fallbackBPP-1) {
		sorted := colors[:palCount]
		slices.SortFunc(sorted, func(a, b palEntry) int {
			aa, ba := a.color>>24, b.color>>24
			if aa < 255 && ba == 255 {
				return -1
			}
			if aa == 255 && ba < 255 {
				return 1
			}
			if c := cmp.Compare(b.freq, a.freq); c != 0 {
				return c
			}
			return cmp.Compare(a.color, b.color)
		})
		bitDepth := byte(8)
		switch {
		case palCount <= 2:
			bitDepth = 1
		case palCount <= 4:
			bitDepth = 2
		case palCount <= 16:
			bitDepth = 4
		}
		res := pngScanResult{
			colorType: 3,
			bitDepth:  bitDepth,
			bpp:       1,
			palCount:  palCount,
		}
		for idx, e := range sorted {
			c := e.color
			r, g, b, a := byte(c), byte(c>>8), byte(c>>16), byte(c>>24)
			res.palRGB[idx*3] = r
			res.palRGB[idx*3+1] = g
			res.palRGB[idx*3+2] = b
			res.palAlpha[idx] = a
			if a < 255 {
				res.trnsCount = idx + 1
			}
			slot := ((c * 0x9e3779b1) >> 23) & pngPalHashMask
			for res.hashVals[slot] != 0 {
				slot = (slot + 1) & pngPalHashMask
			}
			res.hashKeys[slot] = c
			res.hashVals[slot] = uint16(idx + 1)
		}
		return res
	}
	if gray && !opaque {
		return pngScanResult{colorType: 4, bitDepth: 8, bpp: 2}
	}
	if opaque {
		return pngScanResult{colorType: 2, bitDepth: 8, bpp: 3}
	}
	return pngScanResult{colorType: 6, bitDepth: 8, bpp: 4}
}

// lookupPaletteIndex 在预建512槽开放寻址哈希表中O(1)查找打包RGBA对应的调色板索引
// 入参: key 打包非预乘RGBA键
// 返回: byte 调色板索引
func (s *pngScanResult) lookupPaletteIndex(key uint32) byte {
	slot := ((key * 0x9e3779b1) >> 23) & pngPalHashMask
	for {
		if s.hashKeys[slot] == key && s.hashVals[slot] != 0 {
			return byte(s.hashVals[slot] - 1)
		}
		slot = (slot + 1) & pngPalHashMask
	}
}

// packPNGRow 将源RGBA或NRGBA扫描行按目标RFC 2083颜色类型打包为紧凑字节行
// 入参: dst 输出紧凑行, src 源4字节像素行, colorType 目标颜色类型(0/2/3/4/6), premul 源像素是否预乘, scan 调色板查找结构
func packPNGRow(dst, src []byte, colorType byte, premul bool, scan *pngScanResult) {
	n := len(src)
	switch colorType {
	case 0:
		di := 0
		for si := 0; si < n; si += 4 {
			dst[di] = src[si]
			di++
		}
	case 2:
		di := 0
		si := 0
		for ; si+16 <= n; si += 16 {
			dst[di], dst[di+1], dst[di+2] = src[si], src[si+1], src[si+2]
			dst[di+3], dst[di+4], dst[di+5] = src[si+4], src[si+5], src[si+6]
			dst[di+6], dst[di+7], dst[di+8] = src[si+8], src[si+9], src[si+10]
			dst[di+9], dst[di+10], dst[di+11] = src[si+12], src[si+13], src[si+14]
			di += 12
		}
		for ; si < n; si += 4 {
			dst[di], dst[di+1], dst[di+2] = src[si], src[si+1], src[si+2]
			di += 3
		}
	case 3:
		var lastKey uint32
		var lastIdx byte
		hasLast := false
		lookup := func(si int) byte {
			key := pngUnpremulKey(src[si], src[si+1], src[si+2], src[si+3], premul)
			if !hasLast || key != lastKey {
				lastKey = key
				lastIdx = scan.lookupPaletteIndex(key)
				hasLast = true
			}
			return lastIdx
		}
		switch scan.bitDepth {
		case 1:
			di := 0
			var acc byte
			shift := uint(7)
			for si := 0; si < n; si += 4 {
				acc |= lookup(si) << shift
				if shift == 0 {
					dst[di] = acc
					di++
					acc = 0
					shift = 7
				} else {
					shift--
				}
			}
			if shift != 7 {
				dst[di] = acc
			}
		case 2:
			di := 0
			var acc byte
			shift := uint(6)
			for si := 0; si < n; si += 4 {
				acc |= lookup(si) << shift
				if shift == 0 {
					dst[di] = acc
					di++
					acc = 0
					shift = 6
				} else {
					shift -= 2
				}
			}
			if shift != 6 {
				dst[di] = acc
			}
		case 4:
			di := 0
			si := 0
			for ; si+8 <= n; si += 8 {
				dst[di] = lookup(si)<<4 | lookup(si+4)
				di++
			}
			if si < n {
				dst[di] = lookup(si) << 4
			}
		default:
			di := 0
			for si := 0; si < n; si += 4 {
				dst[di] = lookup(si)
				di++
			}
		}
	case 4:
		di := 0
		for si := 0; si < n; si += 4 {
			a := src[si+3]
			if !premul || a == 255 {
				dst[di] = src[si]
				dst[di+1] = a
			} else if a == 0 {
				dst[di] = 0
				dst[di+1] = 0
			} else {
				r := src[si]
				if r > a {
					r = a
				}
				dst[di] = uint8((uint32(r) * unpremulRecip[a]) >> 24)
				dst[di+1] = a
			}
			di += 2
		}
	default:
		packPNGRowAlpha(dst, src, premul)
	}
}

// paethAbs 无分支计算32位有符号整数绝对值
// 入参: v 有符号整数
// 返回: int32 绝对值
func paethAbs(v int32) int32 {
	m := v >> 31
	return (v ^ m) - m
}

// paethPredictor 按RFC 2083 6.6执行可内联无分支Paeth行滤波预测
// 入参: a 左像素通道, b 上像素通道, c 左上像素通道
// 返回: byte 预测字节
func paethPredictor(a, b, c byte) byte {
	ia, ib, ic := int32(a), int32(b), int32(c)
	pa := ib - ic
	if pa < 0 {
		pa = -pa
	}
	pb := ia - ic
	if pb < 0 {
		pb = -pb
	}
	pc := ia + ib - ic - ic
	if pc < 0 {
		pc = -pc
	}
	if pa <= pb && pa <= pc {
		return a
	}
	if pb <= pc {
		return b
	}
	return c
}

// filterPackOpaqueRGBAdler 在单遍扫描中融合整行相等快路、不透明RGBA到RGB打包、含Average/Paeth的抽样行滤波与Adler-32增量计算
// 入参: curSrc 当前4字节像素行, prevSrc 上一4字节像素行（首行为nil）, out 带1字节滤镜头的输出行, adler 当前校验和, tryPaeth 是否启用Paeth择优
// 返回: uint32 更新后的Adler-32校验和
func filterPackOpaqueRGBAdler(curSrc, prevSrc, out []byte, adler uint32, tryPaeth bool) uint32 {
	n := len(curSrc)
	dst := out[1:]
	if prevSrc != nil && bytes.Equal(curSrc, prevSrc) {
		out[0] = 2
		clear(dst)
		return pngAdler32UpdateZeroUpRow(adler, len(dst))
	}
	s1, s2 := adler&0xffff, adler>>16
	const blockSrcBytes = 1848 * 4
	if prevSrc == nil {
		var scoreSub, scoreAvg int32
		for i := 0; i < n; i += 28 {
			if i >= 4 {
				scoreSub += paethAbs(int32(int8(curSrc[i] - curSrc[i-4])))
				scoreSub += paethAbs(int32(int8(curSrc[i+1] - curSrc[i-3])))
				scoreSub += paethAbs(int32(int8(curSrc[i+2] - curSrc[i-2])))
				scoreAvg += paethAbs(int32(int8(curSrc[i] - (curSrc[i-4] >> 1))))
				scoreAvg += paethAbs(int32(int8(curSrc[i+1] - (curSrc[i-3] >> 1))))
				scoreAvg += paethAbs(int32(int8(curSrc[i+2] - (curSrc[i-2] >> 1))))
			} else {
				scoreSub += paethAbs(int32(int8(curSrc[i])))
				scoreSub += paethAbs(int32(int8(curSrc[i+1])))
				scoreSub += paethAbs(int32(int8(curSrc[i+2])))
				scoreAvg += paethAbs(int32(int8(curSrc[i])))
				scoreAvg += paethAbs(int32(int8(curSrc[i+1])))
				scoreAvg += paethAbs(int32(int8(curSrc[i+2])))
			}
		}
		if scoreAvg < scoreSub {
			out[0] = 3
			s1 += 3
			s2 += s1
			r0, g0, b0 := curSrc[0], curSrc[1], curSrc[2]
			dst[0], dst[1], dst[2] = r0, g0, b0
			s1 += uint32(r0)
			s2 += s1
			s1 += uint32(g0)
			s2 += s1
			s1 += uint32(b0)
			s2 += s1
			di := 3
			for si := 4; si < n; {
				end := min(si+blockSrcBytes, n)
				for ; si < end; si += 4 {
					dr := curSrc[si] - (curSrc[si-4] >> 1)
					dg := curSrc[si+1] - (curSrc[si-3] >> 1)
					db := curSrc[si+2] - (curSrc[si-2] >> 1)
					dst[di], dst[di+1], dst[di+2] = dr, dg, db
					di += 3
					s1 += uint32(dr)
					s2 += s1
					s1 += uint32(dg)
					s2 += s1
					s1 += uint32(db)
					s2 += s1
				}
				s1 %= pngAdlerMod
				s2 %= pngAdlerMod
			}
			s1 %= pngAdlerMod
			s2 %= pngAdlerMod
			return s2<<16 | s1
		}
		out[0] = 1
		s1 += 1
		s2 += s1
		r0, g0, b0 := curSrc[0], curSrc[1], curSrc[2]
		dst[0], dst[1], dst[2] = r0, g0, b0
		s1 += uint32(r0)
		s2 += s1
		s1 += uint32(g0)
		s2 += s1
		s1 += uint32(b0)
		s2 += s1
		di := 3
		for si := 4; si < n; {
			end := min(si+blockSrcBytes, n)
			for ; si < end; si += 4 {
				dr := curSrc[si] - curSrc[si-4]
				dg := curSrc[si+1] - curSrc[si-3]
				db := curSrc[si+2] - curSrc[si-2]
				dst[di], dst[di+1], dst[di+2] = dr, dg, db
				di += 3
				s1 += uint32(dr)
				s2 += s1
				s1 += uint32(dg)
				s2 += s1
				s1 += uint32(db)
				s2 += s1
			}
			s1 %= pngAdlerMod
			s2 %= pngAdlerMod
		}
		s1 %= pngAdlerMod
		s2 %= pngAdlerMod
		return s2<<16 | s1
	}
	var scoreUp, scoreSub, scoreAvg, scorePaeth int32
	for i := 0; i < n; i += 28 {
		cr, cg, cb := curSrc[i], curSrc[i+1], curSrc[i+2]
		ur, ug, ub := prevSrc[i], prevSrc[i+1], prevSrc[i+2]
		scoreUp += paethAbs(int32(int8(cr - ur)))
		scoreUp += paethAbs(int32(int8(cg - ug)))
		scoreUp += paethAbs(int32(int8(cb - ub)))
		if i >= 4 {
			lr, lg, lb := curSrc[i-4], curSrc[i-3], curSrc[i-2]
			scoreSub += paethAbs(int32(int8(cr - lr)))
			scoreSub += paethAbs(int32(int8(cg - lg)))
			scoreSub += paethAbs(int32(int8(cb - lb)))
			scoreAvg += paethAbs(int32(int8(cr - byte((uint16(lr)+uint16(ur))>>1))))
			scoreAvg += paethAbs(int32(int8(cg - byte((uint16(lg)+uint16(ug))>>1))))
			scoreAvg += paethAbs(int32(int8(cb - byte((uint16(lb)+uint16(ub))>>1))))
			if tryPaeth {
				scorePaeth += paethAbs(int32(int8(cr - paethPredictor(lr, ur, prevSrc[i-4]))))
				scorePaeth += paethAbs(int32(int8(cg - paethPredictor(lg, ug, prevSrc[i-3]))))
				scorePaeth += paethAbs(int32(int8(cb - paethPredictor(lb, ub, prevSrc[i-2]))))
			}
		} else {
			scoreSub += paethAbs(int32(int8(cr)))
			scoreSub += paethAbs(int32(int8(cg)))
			scoreSub += paethAbs(int32(int8(cb)))
			scoreAvg += paethAbs(int32(int8(cr - (ur >> 1))))
			scoreAvg += paethAbs(int32(int8(cg - (ug >> 1))))
			scoreAvg += paethAbs(int32(int8(cb - (ub >> 1))))
			if tryPaeth {
				scorePaeth += paethAbs(int32(int8(cr - ur)))
				scorePaeth += paethAbs(int32(int8(cg - ug)))
				scorePaeth += paethAbs(int32(int8(cb - ub)))
			}
		}
	}
	filterType := byte(2)
	best := scoreUp
	if scoreSub < best {
		best = scoreSub
		filterType = 1
	}
	if scoreAvg < best {
		best = scoreAvg
		filterType = 3
	}
	if tryPaeth && scorePaeth < best {
		filterType = 4
	}
	out[0] = filterType
	s1 += uint32(filterType)
	s2 += s1
	_ = curSrc[n-1]
	_ = prevSrc[n-1]
	_ = dst[len(dst)-1]
	switch filterType {
	case 2:
		di := 0
		for si := 0; si < n; {
			end := min(si+blockSrcBytes, n)
			for ; si < end; si += 4 {
				dr := curSrc[si] - prevSrc[si]
				dg := curSrc[si+1] - prevSrc[si+1]
				db := curSrc[si+2] - prevSrc[si+2]
				dst[di], dst[di+1], dst[di+2] = dr, dg, db
				di += 3
				s1 += uint32(dr)
				s2 += s1
				s1 += uint32(dg)
				s2 += s1
				s1 += uint32(db)
				s2 += s1
			}
			s1 %= pngAdlerMod
			s2 %= pngAdlerMod
		}
	case 1:
		r0, g0, b0 := curSrc[0], curSrc[1], curSrc[2]
		dst[0], dst[1], dst[2] = r0, g0, b0
		s1 += uint32(r0)
		s2 += s1
		s1 += uint32(g0)
		s2 += s1
		s1 += uint32(b0)
		s2 += s1
		di := 3
		for si := 4; si < n; {
			end := min(si+blockSrcBytes, n)
			for ; si < end; si += 4 {
				dr := curSrc[si] - curSrc[si-4]
				dg := curSrc[si+1] - curSrc[si-3]
				db := curSrc[si+2] - curSrc[si-2]
				dst[di], dst[di+1], dst[di+2] = dr, dg, db
				di += 3
				s1 += uint32(dr)
				s2 += s1
				s1 += uint32(dg)
				s2 += s1
				s1 += uint32(db)
				s2 += s1
			}
			s1 %= pngAdlerMod
			s2 %= pngAdlerMod
		}
	case 3:
		dr0 := curSrc[0] - (prevSrc[0] >> 1)
		dg0 := curSrc[1] - (prevSrc[1] >> 1)
		db0 := curSrc[2] - (prevSrc[2] >> 1)
		dst[0], dst[1], dst[2] = dr0, dg0, db0
		s1 += uint32(dr0)
		s2 += s1
		s1 += uint32(dg0)
		s2 += s1
		s1 += uint32(db0)
		s2 += s1
		di := 3
		for si := 4; si < n; {
			end := min(si+blockSrcBytes, n)
			for ; si < end; si += 4 {
				dr := curSrc[si] - byte((uint16(curSrc[si-4])+uint16(prevSrc[si]))>>1)
				dg := curSrc[si+1] - byte((uint16(curSrc[si-3])+uint16(prevSrc[si+1]))>>1)
				db := curSrc[si+2] - byte((uint16(curSrc[si-2])+uint16(prevSrc[si+2]))>>1)
				dst[di], dst[di+1], dst[di+2] = dr, dg, db
				di += 3
				s1 += uint32(dr)
				s2 += s1
				s1 += uint32(dg)
				s2 += s1
				s1 += uint32(db)
				s2 += s1
			}
			s1 %= pngAdlerMod
			s2 %= pngAdlerMod
		}
	default:
		dr0 := curSrc[0] - prevSrc[0]
		dg0 := curSrc[1] - prevSrc[1]
		db0 := curSrc[2] - prevSrc[2]
		dst[0], dst[1], dst[2] = dr0, dg0, db0
		s1 += uint32(dr0)
		s2 += s1
		s1 += uint32(dg0)
		s2 += s1
		s1 += uint32(db0)
		s2 += s1
		di := 3
		for si := 4; si < n; {
			end := min(si+blockSrcBytes, n)
			for ; si < end; si += 4 {
				dr := curSrc[si] - paethPredictor(curSrc[si-4], prevSrc[si], prevSrc[si-4])
				dg := curSrc[si+1] - paethPredictor(curSrc[si-3], prevSrc[si+1], prevSrc[si-3])
				db := curSrc[si+2] - paethPredictor(curSrc[si-2], prevSrc[si+2], prevSrc[si-2])
				dst[di], dst[di+1], dst[di+2] = dr, dg, db
				di += 3
				s1 += uint32(dr)
				s2 += s1
				s1 += uint32(dg)
				s2 += s1
				s1 += uint32(db)
				s2 += s1
			}
			s1 %= pngAdlerMod
			s2 %= pngAdlerMod
		}
	}
	s1 %= pngAdlerMod
	s2 %= pngAdlerMod
	return s2<<16 | s1
}

// filterPNGRowFast 融合整行相等快路与含Average/Paeth的1/8抽样评估，单遍直接写入输出行避免多路候选内存带宽
// 入参: cur 当前打包行, prev 上一打包行（首行为nil）, out 带1字节滤镜头的输出行, bpp 每像素字节数, colorType 颜色类型, tryPaeth 是否评估Paeth
func filterPNGRowFast(cur, prev, out []byte, bpp int, colorType byte, tryPaeth bool) {
	n := len(cur)
	dst := out[1:]
	if prev != nil && bytes.Equal(cur, prev) {
		out[0] = 2
		clear(dst)
		return
	}
	if colorType == 3 {
		if prev != nil {
			var scoreNone, scoreUp int32
			for i := 0; i < n; i += 8 {
				scoreNone += paethAbs(int32(int8(cur[i])))
				scoreUp += paethAbs(int32(int8(cur[i] - prev[i])))
			}
			if scoreUp < scoreNone {
				out[0] = 2
				for i := range n {
					dst[i] = cur[i] - prev[i]
				}
				return
			}
		}
		out[0] = 0
		copy(dst, cur)
		return
	}
	if prev == nil {
		out[0] = 1
		copy(dst[:bpp], cur[:bpp])
		for i := bpp; i < n; i++ {
			dst[i] = cur[i] - cur[i-bpp]
		}
		return
	}
	step := max(bpp*7, 7)
	var scoreUp, scoreSub, scoreAvg, scorePaeth int32
	for i := 0; i < n; i += step {
		for k := range bpp {
			idx := i + k
			if idx >= n {
				break
			}
			cv, uv := cur[idx], prev[idx]
			scoreUp += paethAbs(int32(int8(cv - uv)))
			if idx >= bpp {
				lv := cur[idx-bpp]
				scoreSub += paethAbs(int32(int8(cv - lv)))
				scoreAvg += paethAbs(int32(int8(cv - byte((uint16(lv)+uint16(uv))>>1))))
				if tryPaeth {
					scorePaeth += paethAbs(int32(int8(cv - paethPredictor(lv, uv, prev[idx-bpp]))))
				}
			} else {
				scoreSub += paethAbs(int32(int8(cv)))
				scoreAvg += paethAbs(int32(int8(cv - (uv >> 1))))
				if tryPaeth {
					scorePaeth += paethAbs(int32(int8(cv - uv)))
				}
			}
		}
	}
	filterType := byte(2)
	best := scoreUp
	if scoreSub < best {
		best = scoreSub
		filterType = 1
	}
	if scoreAvg < best {
		best = scoreAvg
		filterType = 3
	}
	if tryPaeth && scorePaeth < best {
		filterType = 4
	}
	out[0] = filterType
	switch filterType {
	case 1:
		copy(dst[:bpp], cur[:bpp])
		for i := bpp; i < n; i++ {
			dst[i] = cur[i] - cur[i-bpp]
		}
	case 2:
		for i := range n {
			dst[i] = cur[i] - prev[i]
		}
	case 3:
		for i := range bpp {
			dst[i] = cur[i] - (prev[i] >> 1)
		}
		for i := bpp; i < n; i++ {
			dst[i] = cur[i] - byte((uint16(cur[i-bpp])+uint16(prev[i]))>>1)
		}
	default:
		for i := range bpp {
			dst[i] = cur[i] - prev[i]
		}
		for i := bpp; i < n; i++ {
			dst[i] = cur[i] - paethPredictor(cur[i-bpp], prev[i], prev[i-bpp])
		}
	}
}

// encodePNGRGBABand 将单个RGBA水平条带按指定颜色类型与压缩级别编码为独立同步DEFLATE条带状态
// 入参: ctx 取消Context, enc 可选复用编码器, pix 条带像素切片, prevSrc 上一条带末行像素（首条带为nil）, width 宽度, rows 条带行数, stride 行字节跨度, colorType 目标颜色类型, bpp 每像素字节数, level 压缩级别, premul 是否预乘, isLast 是否末条带
// 返回: *pngStripeState 条带压缩结果状态, uint32 条带Adler-32, int64 滤波后原始字节数, error 错误信息
func encodePNGRGBABand(ctx context.Context, enc *PNGEncoder, pix, prevSrc []byte, width, rows, stride int, colorType byte, bpp, level int, premul, isLast bool) (*pngStripeState, uint32, int64, error) {
	rowLen := width * bpp
	srcRowBytes := width * 4
	st := enc.acquire(level, nil)
	est := rows * rowLen / 8
	if est > 0 && st.buf.Cap() < est {
		st.buf.Grow(est)
	}
	fusedOpaqueRGB := colorType == 2 && level <= 5
	st.ensureWorkBuffers(rowLen, level, !fusedOpaqueRGB)
	flushBatch := func() error {
		if len(st.batch) == 0 {
			return nil
		}
		_, err := st.fw.write(st.batch)
		st.batch = st.batch[:0]
		return err
	}
	adler := uint32(1)
	var rawBytes int64
	hasPrev := len(prevSrc) == srcRowBytes
	if fusedOpaqueRGB {
		prevRow := prevSrc
		for y := range rows {
			if y&63 == 0 {
				if err := ctx.Err(); err != nil {
					return st, 0, 0, err
				}
			}
			curSrc := pix[y*stride : y*stride+srcRowBytes]
			if hasPrev && bytes.Equal(curSrc, prevRow) {
				if err := flushBatch(); err != nil {
					return st, 0, 0, err
				}
				if err := st.fw.writeZeroUpRow(rowLen); err != nil {
					return st, 0, 0, err
				}
				adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
				rawBytes += int64(rowLen + 1)
				prevRow = curSrc
				continue
			}
			if len(st.batch)+rowLen+1 > cap(st.batch) {
				if err := flushBatch(); err != nil {
					return st, 0, 0, err
				}
			}
			pos := len(st.batch)
			st.batch = st.batch[:pos+rowLen+1]
			var pRow []byte
			if hasPrev {
				pRow = prevRow
			}
			adler = filterPackOpaqueRGBAdler(curSrc, pRow, st.batch[pos:], adler, level >= 6)
			rawBytes += int64(rowLen + 1)
			prevRow = curSrc
			hasPrev = true
		}
	} else {
		raw := st.raw[:rowLen]
		prev := st.prev[:rowLen]
		prevRow := prevSrc
		if hasPrev {
			packPNGRow(prev, prevRow, colorType, premul, nil)
		}
		for y := range rows {
			if y&63 == 0 {
				if err := ctx.Err(); err != nil {
					return st, 0, 0, err
				}
			}
			curSrc := pix[y*stride : y*stride+srcRowBytes]
			if hasPrev && bytes.Equal(curSrc, prevRow) {
				if err := flushBatch(); err != nil {
					return st, 0, 0, err
				}
				if err := st.fw.writeZeroUpRow(rowLen); err != nil {
					return st, 0, 0, err
				}
				adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
				rawBytes += int64(rowLen + 1)
				prevRow = curSrc
				continue
			}
			packPNGRow(raw, curSrc, colorType, premul, nil)
			if len(st.batch)+rowLen+1 > cap(st.batch) {
				if err := flushBatch(); err != nil {
					return st, 0, 0, err
				}
			}
			var pSlice []byte
			if hasPrev {
				pSlice = prev
			}
			if level <= 5 {
				pos := len(st.batch)
				st.batch = st.batch[:pos+rowLen+1]
				rowOut := st.batch[pos:]
				filterPNGRowFast(raw, pSlice, rowOut, bpp, colorType, level >= 6)
				adler = pngAdler32Update(adler, rowOut)
			} else {
				filtered := filterPNGRowBest(raw, pSlice, bpp, colorType, &st.cand)
				adler = pngAdler32Update(adler, filtered)
				st.batch = append(st.batch, filtered...)
			}
			rawBytes += int64(rowLen + 1)
			raw, prev = prev, raw
			prevRow = curSrc
			hasPrev = true
		}
		st.raw, st.prev = raw, prev
	}
	if err := flushBatch(); err != nil {
		return st, 0, 0, err
	}
	if isLast {
		if err := st.fw.close(); err != nil {
			return st, 0, 0, err
		}
	} else {
		if err := st.fw.flush(); err != nil {
			return st, 0, 0, err
		}
	}
	return st, adler, rawBytes, nil
}

// filterPNGRowBest 评估全部5种RFC 2083行滤波器（None/Sub/Up/Average/Paeth），使用无分支带提前剪枝SAD选出最佳候选行
// 入参: cur 当前行, prev 上一行（首行为nil）, bpp 每像素字节数, colorType 颜色类型, cand 5路复用候选缓冲
// 返回: []byte 带1字节滤镜类型头的最佳滤波行切片
func filterPNGRowBest(cur, prev []byte, bpp int, colorType byte, cand *[5][]byte) []byte {
	n := len(cur)
	if prev != nil && bytes.Equal(cur, prev) {
		outUp := cand[2][:n+1]
		outUp[0] = 2
		clear(outUp[1:])
		return outUp
	}
	outNone := cand[0][:n+1]
	outNone[0] = 0
	copy(outNone[1:], cur)
	var bestSAD uint32
	for _, b := range cur {
		v := int32(int8(b))
		m := v >> 31
		bestSAD += uint32((v ^ m) - m)
	}
	bestIdx := 0
	if bestSAD == 0 {
		return outNone
	}
	if colorType == 3 {
		if prev != nil {
			outUp := cand[2][:n+1]
			outUp[0] = 2
			dst := outUp[1:]
			var sad uint32
			for i := range n {
				d := cur[i] - prev[i]
				dst[i] = d
				v := int32(int8(d))
				m := v >> 31
				sad += uint32((v ^ m) - m)
				if sad >= bestSAD {
					break
				}
			}
			if sad < bestSAD {
				return outUp
			}
		}
		return outNone
	}
	outSub := cand[1][:n+1]
	outSub[0] = 1
	dstSub := outSub[1:]
	var sadSub uint32
	for i := range bpp {
		d := cur[i]
		dstSub[i] = d
		v := int32(int8(d))
		m := v >> 31
		sadSub += uint32((v ^ m) - m)
	}
	for i := bpp; i < n; i++ {
		d := cur[i] - cur[i-bpp]
		dstSub[i] = d
		v := int32(int8(d))
		m := v >> 31
		sadSub += uint32((v ^ m) - m)
		if sadSub >= bestSAD {
			break
		}
	}
	if sadSub < bestSAD {
		bestSAD = sadSub
		bestIdx = 1
	}
	if prev == nil {
		outAvg := cand[3][:n+1]
		outAvg[0] = 3
		dstAvg := outAvg[1:]
		var sadAvg uint32
		for i := range bpp {
			d := cur[i]
			dstAvg[i] = d
			v := int32(int8(d))
			m := v >> 31
			sadAvg += uint32((v ^ m) - m)
		}
		for i := bpp; i < n; i++ {
			d := cur[i] - (cur[i-bpp] >> 1)
			dstAvg[i] = d
			v := int32(int8(d))
			m := v >> 31
			sadAvg += uint32((v ^ m) - m)
			if sadAvg >= bestSAD {
				break
			}
		}
		if sadAvg < bestSAD {
			bestIdx = 3
		}
		return cand[bestIdx][:n+1]
	}
	outUp := cand[2][:n+1]
	outUp[0] = 2
	dstUp := outUp[1:]
	var sadUp uint32
	for i := range n {
		d := cur[i] - prev[i]
		dstUp[i] = d
		v := int32(int8(d))
		m := v >> 31
		sadUp += uint32((v ^ m) - m)
		if sadUp >= bestSAD {
			break
		}
	}
	if sadUp < bestSAD {
		bestSAD = sadUp
		bestIdx = 2
	}
	outAvg := cand[3][:n+1]
	outAvg[0] = 3
	dstAvg := outAvg[1:]
	var sadAvg uint32
	for i := range bpp {
		d := cur[i] - (prev[i] >> 1)
		dstAvg[i] = d
		v := int32(int8(d))
		m := v >> 31
		sadAvg += uint32((v ^ m) - m)
	}
	for i := bpp; i < n; i++ {
		d := cur[i] - byte((uint16(cur[i-bpp])+uint16(prev[i]))>>1)
		dstAvg[i] = d
		v := int32(int8(d))
		m := v >> 31
		sadAvg += uint32((v ^ m) - m)
		if sadAvg >= bestSAD {
			break
		}
	}
	if sadAvg < bestSAD {
		bestSAD = sadAvg
		bestIdx = 3
	}
	outPaeth := cand[4][:n+1]
	outPaeth[0] = 4
	dstPaeth := outPaeth[1:]
	var sadPaeth uint32
	for i := range bpp {
		d := cur[i] - prev[i]
		dstPaeth[i] = d
		v := int32(int8(d))
		m := v >> 31
		sadPaeth += uint32((v ^ m) - m)
	}
	for i := bpp; i < n; i++ {
		d := cur[i] - paethPredictor(cur[i-bpp], prev[i], prev[i-bpp])
		dstPaeth[i] = d
		v := int32(int8(d))
		m := v >> 31
		sadPaeth += uint32((v ^ m) - m)
		if sadPaeth >= bestSAD {
			break
		}
	}
	if sadPaeth < bestSAD {
		bestIdx = 4
	}
	return cand[bestIdx][:n+1]
}

// pngAdler32Update 按8字节展开与Adler-32延迟取模块增量更新校验和，避免hash.Hash32分配
// 入参: adler 当前校验和, p 待累加字节切片
// 返回: uint32 更新后校验和
func pngAdler32Update(adler uint32, p []byte) uint32 {
	s1, s2 := adler&0xffff, adler>>16
	for len(p) > 0 {
		var q []byte
		if len(p) > pngAdlerNMax {
			p, q = p[:pngAdlerNMax], p[pngAdlerNMax:]
		}
		for len(p) >= 8 {
			s1 += uint32(p[0])
			s2 += s1
			s1 += uint32(p[1])
			s2 += s1
			s1 += uint32(p[2])
			s2 += s1
			s1 += uint32(p[3])
			s2 += s1
			s1 += uint32(p[4])
			s2 += s1
			s1 += uint32(p[5])
			s2 += s1
			s1 += uint32(p[6])
			s2 += s1
			s1 += uint32(p[7])
			s2 += s1
			p = p[8:]
		}
		for _, x := range p {
			s1 += uint32(x)
			s2 += s1
		}
		s1 %= pngAdlerMod
		s2 %= pngAdlerMod
		p = q
	}
	return s2<<16 | s1
}

// pngAdler32UpdateZeroUpRow 以O(1)恒等式计算[2, 0, 0, ...]全零Up滤波行的Adler-32增量
// 入参: adler 当前校验和, zeroCount 滤波行内零字节数
// 返回: uint32 更新后校验和
func pngAdler32UpdateZeroUpRow(adler uint32, zeroCount int) uint32 {
	s1 := (adler&0xffff + 2) % pngAdlerMod
	s2 := (adler>>16 + s1) % pngAdlerMod
	s2 = uint32((uint64(s2) + uint64(zeroCount)*uint64(s1)) % pngAdlerMod)
	return s2<<16 | s1
}

// pngZlibHeader 返回对应压缩级别且满足RFC 1950校验的2字节zlib头
// 入参: level 压缩级别
// 返回: [2]byte zlib头字节
func pngZlibHeader(level int) [2]byte {
	switch {
	case level <= 1:
		return [2]byte{0x78, 0x01}
	case level <= 5:
		return [2]byte{0x78, 0x5e}
	case level == 6:
		return [2]byte{0x78, 0x9c}
	default:
		return [2]byte{0x78, 0xda}
	}
}

// writePNGTextChunks 依次写出合法的PNG tEXt元数据块
// 入参: w 输出流, chunks 文本块列表
// 返回: error 写入错误
func writePNGTextChunks(w io.Writer, chunks []PNGTextChunk) error {
	for _, tc := range chunks {
		if len(tc.Keyword) == 0 || len(tc.Keyword) > 79 {
			continue
		}
		payload := make([]byte, len(tc.Keyword)+1+len(tc.Text))
		copy(payload, tc.Keyword)
		payload[len(tc.Keyword)] = 0
		copy(payload[len(tc.Keyword)+1:], tc.Text)
		if err := writePNGChunk(w, "tEXt", payload); err != nil {
			return err
		}
	}
	return nil
}

// writePNGChunk 写出单个标准PNG数据块
// 入参: w 输出流, typ 4字节块类型, payload 块载荷
// 返回: error 写入错误
func writePNGChunk(w io.Writer, typ string, payload []byte) error {
	var hdr [8]byte
	binary.BigEndian.PutUint32(hdr[:4], uint32(len(payload)))
	copy(hdr[4:8], typ)
	crc := crc32.Update(crc32.ChecksumIEEE(hdr[4:8]), crc32.IEEETable, payload)
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	if len(payload) > 0 {
		if _, err := w.Write(payload); err != nil {
			return err
		}
	}
	var sum [4]byte
	binary.BigEndian.PutUint32(sum[:], crc)
	_, err := w.Write(sum[:])
	return err
}

// pngAdler32Combine 合并两段连续数据的Adler-32校验和
// 入参: adler1 首段校验和, adler2 续段校验和, len2 续段字节数
// 返回: uint32 合并校验和
func pngAdler32Combine(adler1, adler2 uint32, len2 int64) uint32 {
	rem := uint32(uint64(len2) % pngAdlerMod)
	sum1 := adler1 & 0xffff
	sum2 := (rem * sum1) % pngAdlerMod
	sum1 += (adler2 & 0xffff) + pngAdlerMod - 1
	sum2 += ((adler1 >> 16) & 0xffff) + ((adler2 >> 16) & 0xffff) + pngAdlerMod - rem
	if sum1 >= pngAdlerMod {
		sum1 -= pngAdlerMod
	}
	if sum1 >= pngAdlerMod {
		sum1 -= pngAdlerMod
	}
	if sum2 >= (pngAdlerMod << 1) {
		sum2 -= pngAdlerMod << 1
	}
	if sum2 >= pngAdlerMod {
		sum2 -= pngAdlerMod
	}
	return sum1 | (sum2 << 16)
}

// normalizePacked1BitRow 将单行1-bit打包位图规范化为PNG灰度位序（0黑1白、清零末字节未用低位）
// 入参: dst 输出规范行, src 源打包行, inverted 是否位1为黑位0为白, tailMask 末字节有效位掩码
func normalizePacked1BitRow(dst, src []byte, inverted bool, tailMask byte) {
	n := len(dst)
	if inverted {
		i := 0
		for ; i+8 <= n; i += 8 {
			binary.LittleEndian.PutUint64(dst[i:], ^binary.LittleEndian.Uint64(src[i:]))
		}
		for ; i < n; i++ {
			dst[i] = ^src[i]
		}
	} else {
		copy(dst, src)
	}
	dst[n-1] &= tailMask
}

// packPNGRowAlpha 将含Alpha的RGBA或NRGBA扫描行打包为非预乘RGBA行，预乘像素通过256项倒数表无除法精确反预乘
// 入参: dst 输出扫描行, src 源4字节像素行, premul 源像素是否预乘
func packPNGRowAlpha(dst, src []byte, premul bool) {
	if !premul {
		copy(dst, src)
		return
	}
	n := len(src)
	for si := 0; si < n; si += 4 {
		a := src[si+3]
		if a == 255 {
			dst[si] = src[si]
			dst[si+1] = src[si+1]
			dst[si+2] = src[si+2]
			dst[si+3] = 255
		} else if a == 0 {
			binary.LittleEndian.PutUint32(dst[si:], 0)
		} else {
			rec := unpremulRecip[a]
			r, g, b := src[si], src[si+1], src[si+2]
			if r > a {
				r = a
			}
			if g > a {
				g = a
			}
			if b > a {
				b = a
			}
			dst[si] = uint8((uint32(r) * rec) >> 24)
			dst[si+1] = uint8((uint32(g) * rec) >> 24)
			dst[si+2] = uint8((uint32(b) * rec) >> 24)
			dst[si+3] = a
		}
	}
}
