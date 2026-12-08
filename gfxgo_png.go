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
	"hash/crc32"
	"image"
	"image/png"
	"io"
	"runtime"
	"sync"
)

// PNG编码常量定义（Adler-32模数、延迟取模跨度、流式IDAT块尺寸与缓存上限）
const (
	pngAdlerMod         = 65521
	pngAdlerNMax        = 5552
	pngIDATBufSize      = 256 << 10
	pngBatchBufSize     = 64 << 10
	pngEncoderMaxBufCap = 16 << 20
	pngEncoderMaxSlots  = 16
)

// PNGTextChunk 定义写入PNG文件的tEXt元数据块
type PNGTextChunk struct {
	Keyword string
	Text    string
}

// PNGEncoder 并发安全的可复用无损PNG编码器，持久保留条带DEFLATE状态与行缓冲以消除GC抖动
type PNGEncoder struct {
	mu    sync.Mutex
	slots []*pngStripeState
}

// pngStripeState 保存单个PNG条带编码所需的压缩器、批输出与扫描行工作缓冲
type pngStripeState struct {
	fw    *pngFlateWriter
	buf   bytes.Buffer
	batch []byte
	raw   []byte
	prev  []byte
}

// pngIDATWriter 以256KB固定缓冲流式写出标准RFC 2083多IDAT数据块
type pngIDATWriter struct {
	dst io.Writer
	n   int
	buf [pngIDATBufSize]byte
}

// PNGEncodeOptions 定义无损并行PNG编码参数，CompressionLevel为零时默认采用级别5，Workers非正时按核数自动切分条带
// KnownOpaque为true时跳过全图透明扫描直出RGB24，仅在调用方确认图像全不透明时启用
type PNGEncodeOptions struct {
	CompressionLevel int
	Workers          int
	TextChunks       []PNGTextChunk
	Encoder          *PNGEncoder
	KnownOpaque      bool
}

// pngStripePool、pngIDATPool与unpremulRecip分别池化条带状态、流式IDAT缓冲并预建精确反预乘倒数表
var (
	pngStripePool sync.Pool
	pngIDATPool   = sync.Pool{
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

// Encode 按标准RFC 1950/1951无损编码PNG图像并复用内部压缩器与行缓冲
// 入参: w 输出流, img 源图像, opts 编码选项
// 返回: error 编码或写入错误
func (e *PNGEncoder) Encode(w io.Writer, img image.Image, opts PNGEncodeOptions) error {
	return e.EncodeContext(context.Background(), w, img, opts)
}

// EncodeContext 按标准RFC 1950/1951无损编码PNG图像、响应Context取消并复用内部工作状态
// 入参: ctx 取消Context, w 输出流, img 源图像, opts 编码选项
// 返回: error 编码、写入或取消错误
func (e *PNGEncoder) EncodeContext(ctx context.Context, w io.Writer, img image.Image, opts PNGEncodeOptions) error {
	opts.Encoder = e
	return EncodePNGContext(ctx, w, img, opts)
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
			fw:    newPNGFlateWriter(io.Discard, level),
			batch: make([]byte, 0, pngBatchBufSize),
		}
	} else {
		st.fw.setLevel(level)
	}
	st.buf.Reset()
	st.batch = st.batch[:0]
	if dst == nil {
		dst = &st.buf
	}
	st.fw.reset(dst)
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
	st.fw.reset(io.Discard)
	if e != nil {
		e.mu.Lock()
		if len(e.slots) < pngEncoderMaxSlots {
			e.slots = append(e.slots, st)
		}
		e.mu.Unlock()
		return
	}
	pngStripePool.Put(st)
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

// EncodePNG 按标准RFC 1950/1951无损编码PNG图像
// 入参: w 输出流, img 源图像, opts 编码选项
// 返回: error 编码或写入错误
func EncodePNG(w io.Writer, img image.Image, opts PNGEncodeOptions) error {
	return EncodePNGContext(context.Background(), w, img, opts)
}

// EncodePNGContext 按标准RFC 1950/1951无损编码PNG图像并响应Context取消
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
	switch src := img.(type) {
	case *image.RGBA:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width*4, height) {
			return ErrInvalid
		}
		pix = src.Pix[off:]
		stride = src.Stride
		premul = true
	case *image.NRGBA:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width*4, height) {
			return ErrInvalid
		}
		pix = src.Pix[off:]
		stride = src.Stride
		premul = false
	default:
		if len(opts.TextChunks) == 0 {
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
		if err := writePNGTextChunks(w, opts.TextChunks); err != nil {
			return err
		}
		_, err := w.Write(raw[33:])
		return err
	}
	level := opts.CompressionLevel
	if level == 0 {
		level = 5
	}
	if level < 1 {
		level = 1
	} else if level > 9 {
		level = 9
	}
	workers := opts.Workers
	if workers <= 0 {
		workers = min(8, runtime.GOMAXPROCS(0))
	}
	if workers > height/64 {
		workers = max(1, height/64)
	}
	opaque := opts.KnownOpaque || pngImageOpaque(pix, width, height, stride)
	bpp := 4
	colorType := byte(6)
	if opaque {
		bpp = 3
		colorType = 2
	}
	var hdr [8 + 25]byte
	copy(hdr[:8], "\x89PNG\r\n\x1a\n")
	binary.BigEndian.PutUint32(hdr[8:12], 13)
	copy(hdr[12:16], "IHDR")
	binary.BigEndian.PutUint32(hdr[16:20], uint32(width))
	binary.BigEndian.PutUint32(hdr[20:24], uint32(height))
	hdr[24] = 8
	hdr[25] = colorType
	binary.BigEndian.PutUint32(hdr[29:33], crc32.ChecksumIEEE(hdr[12:29]))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	if len(opts.TextChunks) > 0 {
		if err := writePNGTextChunks(w, opts.TextChunks); err != nil {
			return err
		}
	}
	zlibHdr := pngZlibHeader(level)
	iw := acquirePNGIDATWriter(w)
	defer releasePNGIDATWriter(iw)
	if _, err := iw.Write(zlibHdr[:]); err != nil {
		return err
	}
	enc := opts.Encoder
	rowLen := width * bpp
	srcRowBytes := width * 4
	tryPaeth := level >= 6
	encodeStripe := func(runCtx context.Context, dst io.Writer, startY, endY int, isLast bool) (*pngStripeState, uint32, int64, error) {
		st := enc.acquire(level, dst)
		if dst == nil {
			est := (endY - startY) * rowLen / 8
			if est > 0 && st.buf.Cap() < est {
				st.buf.Grow(est)
			}
		}
		needBatch := max(pngBatchBufSize, (rowLen+1)*2)
		if cap(st.batch) < needBatch {
			st.batch = make([]byte, 0, needBatch)
		}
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
		if opaque {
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
				rowOut := st.batch[pos:]
				var pRow []byte
				if hasPrev {
					pRow = prevSrc
				}
				adler = filterPackOpaqueRGBAdler(curSrc, pRow, rowOut, adler, tryPaeth)
				rawBytes += int64(rowLen + 1)
				prevSrc = curSrc
				hasPrev = true
			}
		} else {
			if cap(st.raw) < rowLen {
				st.raw = make([]byte, rowLen)
			}
			if cap(st.prev) < rowLen {
				st.prev = make([]byte, rowLen)
			}
			raw := st.raw[:rowLen]
			prev := st.prev[:rowLen]
			hasPrev := false
			var prevSrc []byte
			if startY > 0 {
				prevSrc = pix[(startY-1)*stride : (startY-1)*stride+srcRowBytes]
				packPNGRowAlpha(prev, prevSrc, premul)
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
				packPNGRowAlpha(raw, curSrc, premul)
				if len(st.batch)+rowLen+1 > cap(st.batch) {
					if err := flushBatch(); err != nil {
						return st, 0, 0, err
					}
				}
				pos := len(st.batch)
				st.batch = st.batch[:pos+rowLen+1]
				rowOut := st.batch[pos:]
				var pSlice []byte
				if hasPrev {
					pSlice = prev
				}
				filterPNGRow(raw, pSlice, rowOut, 4, tryPaeth)
				adler = pngAdler32Update(adler, rowOut)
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

// pngImageOpaque 按8像素uint64并行展开高速检查RGBA或NRGBA图像是否全不透明
// 入参: pix 像素切片, width 宽度, height 高度, stride 行字节跨度
// 返回: bool 是否所有像素Alpha均为255
func pngImageOpaque(pix []byte, width, height, stride int) bool {
	rowBytes := width * 4
	const alphaMask64 = uint64(0xFF000000FF000000)
	for y := 0; y < height; y++ {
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

// paethAbs 无分支计算32位有符号整数绝对值
// 入参: v 有符号整数
// 返回: int32 绝对值
func paethAbs(v int32) int32 {
	m := v >> 31
	return (v ^ m) - m
}

// paethPredictor 按RFC 2083 6.6执行无分支Paeth行滤波预测
// 入参: a 左像素通道, b 上像素通道, c 左上像素通道
// 返回: byte 预测字节
func paethPredictor(a, b, c byte) byte {
	ia, ib, ic := int32(a), int32(b), int32(c)
	pa := paethAbs(ib - ic)
	pb := paethAbs(ia - ic)
	pc := paethAbs(ia + ib - ic - ic)
	if pa <= pb && pa <= pc {
		return a
	}
	if pb <= pc {
		return b
	}
	return c
}

// filterPackOpaqueRGBAdler 在单遍扫描中融合不透明RGBA到RGB打包、行滤波与Adler-32增量计算
// 入参: curSrc 当前4字节像素行, prevSrc 上一4字节像素行（首行为nil）, out 带1字节滤镜头的输出行, adler 当前校验和, tryPaeth 是否启用Paeth择优
// 返回: uint32 更新后的Adler-32校验和
func filterPackOpaqueRGBAdler(curSrc, prevSrc, out []byte, adler uint32, tryPaeth bool) uint32 {
	n := len(curSrc)
	s1, s2 := adler&0xffff, adler>>16
	dst := out[1:]
	const blockSrcBytes = 1848 * 4
	if prevSrc == nil {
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
	var scoreUp, scoreSub, scorePaeth int32
	for i := 0; i < n; i += 32 {
		scoreUp += paethAbs(int32(int8(curSrc[i] - prevSrc[i])))
		scoreUp += paethAbs(int32(int8(curSrc[i+1] - prevSrc[i+1])))
		scoreUp += paethAbs(int32(int8(curSrc[i+2] - prevSrc[i+2])))
		if i >= 4 {
			scoreSub += paethAbs(int32(int8(curSrc[i] - curSrc[i-4])))
			scoreSub += paethAbs(int32(int8(curSrc[i+1] - curSrc[i-3])))
			scoreSub += paethAbs(int32(int8(curSrc[i+2] - curSrc[i-2])))
			if tryPaeth {
				scorePaeth += paethAbs(int32(int8(curSrc[i] - paethPredictor(curSrc[i-4], prevSrc[i], prevSrc[i-4]))))
				scorePaeth += paethAbs(int32(int8(curSrc[i+1] - paethPredictor(curSrc[i-3], prevSrc[i+1], prevSrc[i-3]))))
				scorePaeth += paethAbs(int32(int8(curSrc[i+2] - paethPredictor(curSrc[i-2], prevSrc[i+2], prevSrc[i-2]))))
			}
		} else {
			scoreSub += paethAbs(int32(int8(curSrc[i])))
			scoreSub += paethAbs(int32(int8(curSrc[i+1])))
			scoreSub += paethAbs(int32(int8(curSrc[i+2])))
			if tryPaeth {
				scorePaeth += paethAbs(int32(int8(curSrc[i] - prevSrc[i])))
				scorePaeth += paethAbs(int32(int8(curSrc[i+1] - prevSrc[i+1])))
				scorePaeth += paethAbs(int32(int8(curSrc[i+2] - prevSrc[i+2])))
			}
		}
	}
	filterType := byte(2)
	best := scoreUp
	if scoreSub < best {
		best = scoreSub
		filterType = 1
	}
	if tryPaeth && scorePaeth < best {
		filterType = 4
	}
	out[0] = filterType
	s1 += uint32(filterType)
	s2 += s1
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

// pngAdler32Update 按Adler-32延迟取模块增量更新校验和，避免hash.Hash32分配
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

// filterPNGRow 自适应选择Up、Sub或高压缩档Paeth行滤波器
// 入参: cur 当前行, prev 上一行（首行为nil）, out 带1字节滤镜头的输出缓冲, bpp 每像素字节数, tryPaeth 是否评估Paeth
func filterPNGRow(cur, prev, out []byte, bpp int, tryPaeth bool) {
	n := len(cur)
	if prev != nil && bytes.Equal(cur, prev) {
		out[0] = 2
		clear(out[1 : 1+n])
		return
	}
	dst := out[1 : 1+n]
	if prev == nil {
		out[0] = 1
		copy(dst[:bpp], cur[:bpp])
		i := bpp
		for ; i+8 <= n; i += 8 {
			dst[i] = cur[i] - cur[i-bpp]
			dst[i+1] = cur[i+1] - cur[i+1-bpp]
			dst[i+2] = cur[i+2] - cur[i+2-bpp]
			dst[i+3] = cur[i+3] - cur[i+3-bpp]
			dst[i+4] = cur[i+4] - cur[i+4-bpp]
			dst[i+5] = cur[i+5] - cur[i+5-bpp]
			dst[i+6] = cur[i+6] - cur[i+6-bpp]
			dst[i+7] = cur[i+7] - cur[i+7-bpp]
		}
		for ; i < n; i++ {
			dst[i] = cur[i] - cur[i-bpp]
		}
		return
	}
	var scoreUp, scoreSub, scorePaeth int32
	for i := 0; i < n; i += 8 {
		scoreUp += paethAbs(int32(int8(cur[i] - prev[i])))
		if i >= bpp {
			scoreSub += paethAbs(int32(int8(cur[i] - cur[i-bpp])))
			if tryPaeth {
				scorePaeth += paethAbs(int32(int8(cur[i] - paethPredictor(cur[i-bpp], prev[i], prev[i-bpp]))))
			}
		} else {
			scoreSub += paethAbs(int32(int8(cur[i])))
			if tryPaeth {
				scorePaeth += paethAbs(int32(int8(cur[i] - prev[i])))
			}
		}
	}
	filterType := byte(2)
	best := scoreUp
	if scoreSub < best {
		best = scoreSub
		filterType = 1
	}
	if tryPaeth && scorePaeth < best {
		filterType = 4
	}
	out[0] = filterType
	if filterType == 2 {
		i := 0
		for ; i+8 <= n; i += 8 {
			dst[i] = cur[i] - prev[i]
			dst[i+1] = cur[i+1] - prev[i+1]
			dst[i+2] = cur[i+2] - prev[i+2]
			dst[i+3] = cur[i+3] - prev[i+3]
			dst[i+4] = cur[i+4] - prev[i+4]
			dst[i+5] = cur[i+5] - prev[i+5]
			dst[i+6] = cur[i+6] - prev[i+6]
			dst[i+7] = cur[i+7] - prev[i+7]
		}
		for ; i < n; i++ {
			dst[i] = cur[i] - prev[i]
		}
		return
	}
	if filterType == 4 {
		for i := range bpp {
			dst[i] = cur[i] - prev[i]
		}
		for i := bpp; i < n; i++ {
			dst[i] = cur[i] - paethPredictor(cur[i-bpp], prev[i], prev[i-bpp])
		}
		return
	}
	copy(dst[:bpp], cur[:bpp])
	i := bpp
	for ; i+8 <= n; i += 8 {
		dst[i] = cur[i] - cur[i-bpp]
		dst[i+1] = cur[i+1] - cur[i+1-bpp]
		dst[i+2] = cur[i+2] - cur[i+2-bpp]
		dst[i+3] = cur[i+3] - cur[i+3-bpp]
		dst[i+4] = cur[i+4] - cur[i+4-bpp]
		dst[i+5] = cur[i+5] - cur[i+5-bpp]
		dst[i+6] = cur[i+6] - cur[i+6-bpp]
		dst[i+7] = cur[i+7] - cur[i+7-bpp]
	}
	for ; i < n; i++ {
		dst[i] = cur[i] - cur[i-bpp]
	}
}
