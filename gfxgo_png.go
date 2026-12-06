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
	"compress/flate"
	"context"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/png"
	"io"
	"runtime"
	"sync"
)

// pngAdlerMod定义Adler-32校验和模数、延迟取模块长与编码器缓存上限
const (
	pngAdlerMod         = 65521
	pngAdlerNMax        = 5552
	pngEncoderMaxBufCap = 16 << 20
	pngEncoderMaxSlots  = 16
)

// pngFlatePools 按DEFLATE压缩级别缓存并复用压缩器实例
var pngFlatePools [10]sync.Pool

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

// pngStripeState 保存单个PNG条带编码所需的压缩器、输出与扫描行工作缓冲
type pngStripeState struct {
	level   int
	fw      *flate.Writer
	buf     bytes.Buffer
	raw     []byte
	prev    []byte
	out     []byte
	zeroRow []byte
}

// PNGEncodeOptions 定义无损并行PNG编码参数，CompressionLevel为零时默认采用级别5，Workers非正时按核数自动切分条带
type PNGEncodeOptions struct {
	CompressionLevel int
	Workers          int
	TextChunks       []PNGTextChunk
	Encoder          *PNGEncoder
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

// acquire 从编码器持久空闲槽中借用条带工作状态
// 入参: level 压缩级别
// 返回: *pngStripeState 条带状态
func (e *PNGEncoder) acquire(level int) *pngStripeState {
	if e != nil {
		e.mu.Lock()
		n := len(e.slots)
		if n > 0 {
			st := e.slots[n-1]
			e.slots[n-1] = nil
			e.slots = e.slots[:n-1]
			e.mu.Unlock()
			if st.level != level {
				st.fw, _ = flate.NewWriter(&st.buf, level)
				st.level = level
			} else {
				st.fw.Reset(&st.buf)
			}
			st.buf.Reset()
			return st
		}
		e.mu.Unlock()
		st := &pngStripeState{level: level}
		st.fw, _ = flate.NewWriter(&st.buf, level)
		return st
	}
	st := &pngStripeState{level: level}
	st.fw = acquirePNGFlate(level, &st.buf)
	return st
}

// release 将条带工作状态归还编码器或全局池，超大输出缓冲按上限释放
// 入参: st 条带状态
func (e *PNGEncoder) release(st *pngStripeState) {
	if st == nil {
		return
	}
	if e != nil {
		if st.buf.Cap() > pngEncoderMaxBufCap {
			st.buf = bytes.Buffer{}
		} else {
			st.buf.Reset()
		}
		st.fw.Reset(io.Discard)
		e.mu.Lock()
		if len(e.slots) < pngEncoderMaxSlots {
			e.slots = append(e.slots, st)
		}
		e.mu.Unlock()
		return
	}
	if st.fw != nil {
		releasePNGFlate(st.level, st.fw)
		st.fw = nil
	}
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
		pix = src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):]
		stride = src.Stride
		premul = true
	case *image.NRGBA:
		pix = src.Pix[src.PixOffset(bounds.Min.X, bounds.Min.Y):]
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
	if level < flate.BestSpeed {
		level = flate.BestSpeed
	} else if level > flate.BestCompression {
		level = flate.BestCompression
	}
	workers := opts.Workers
	if workers <= 0 {
		workers = min(8, runtime.GOMAXPROCS(0))
	}
	if workers > height/64 {
		workers = max(1, height/64)
	}
	opaque := pngImageOpaque(pix, width, height, stride)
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
	type stripeResult struct {
		state  *pngStripeState
		adler  uint32
		rawLen int64
		err    error
	}
	enc := opts.Encoder
	rowLen := width * bpp
	srcRowBytes := width * 4
	encodeStripe := func(startY, endY int, isLast bool) stripeResult {
		st := enc.acquire(level)
		est := (endY - startY) * rowLen / 8
		if est > 0 && st.buf.Cap() < est {
			st.buf.Grow(est)
		}
		if cap(st.raw) < rowLen {
			st.raw = make([]byte, rowLen)
		}
		if cap(st.prev) < rowLen {
			st.prev = make([]byte, rowLen)
		}
		if cap(st.out) < rowLen+1 {
			st.out = make([]byte, rowLen+1)
		}
		if cap(st.zeroRow) < rowLen+1 {
			st.zeroRow = make([]byte, rowLen+1)
		}
		raw := st.raw[:rowLen]
		prev := st.prev[:rowLen]
		out := st.out[:rowLen+1]
		zeroRow := st.zeroRow[:rowLen+1]
		zeroRow[0] = 2
		hasPrev := false
		var prevSrc []byte
		if startY > 0 {
			prevSrc = pix[(startY-1)*stride : (startY-1)*stride+srcRowBytes]
			packPNGRow(prev, prevSrc, opaque, premul)
			hasPrev = true
		}
		adler := uint32(1)
		var rawBytes int64
		for y := startY; y < endY; y++ {
			if (y-startY)&63 == 0 {
				if err := ctx.Err(); err != nil {
					return stripeResult{state: st, err: err}
				}
			}
			curSrc := pix[y*stride : y*stride+srcRowBytes]
			if hasPrev && bytes.Equal(curSrc, prevSrc) {
				if _, err := st.fw.Write(zeroRow); err != nil {
					return stripeResult{state: st, err: err}
				}
				adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
				rawBytes += int64(rowLen + 1)
				prevSrc = curSrc
				continue
			}
			packPNGRow(raw, curSrc, opaque, premul)
			var pSlice []byte
			if hasPrev {
				pSlice = prev
			}
			filterPNGRow(raw, pSlice, out, bpp)
			raw, prev = prev, raw
			prevSrc = curSrc
			hasPrev = true
			if _, err := st.fw.Write(out); err != nil {
				return stripeResult{state: st, err: err}
			}
			adler = pngAdler32Update(adler, out)
			rawBytes += int64(len(out))
		}
		st.raw, st.prev = raw, prev
		if isLast {
			if err := st.fw.Close(); err != nil {
				return stripeResult{state: st, err: err}
			}
		} else {
			if err := st.fw.Flush(); err != nil {
				return stripeResult{state: st, err: err}
			}
		}
		return stripeResult{state: st, adler: adler, rawLen: rawBytes}
	}
	results := make([]stripeResult, workers)
	defer func() {
		for i := range results {
			if results[i].state != nil {
				enc.release(results[i].state)
			}
		}
	}()
	if workers == 1 {
		results[0] = encodeStripe(0, height, true)
	} else {
		var wg sync.WaitGroup
		for wi := 0; wi < workers; wi++ {
			y0 := wi * height / workers
			y1 := (wi + 1) * height / workers
			isLast := wi == workers-1
			wg.Add(1)
			go func(idx, startY, endY int, last bool) {
				defer wg.Done()
				results[idx] = encodeStripe(startY, endY, last)
			}(wi, y0, y1, isLast)
		}
		wg.Wait()
	}
	var totalLen int64 = 2 + 4
	var combinedAdler uint32
	for i, res := range results {
		if res.err != nil {
			return res.err
		}
		totalLen += int64(res.state.buf.Len())
		if i == 0 {
			combinedAdler = res.adler
		} else {
			combinedAdler = pngAdler32Combine(combinedAdler, res.adler, res.rawLen)
		}
	}
	zlibHdr := pngZlibHeader(level)
	const maxIDATChunk = 1 << 28
	if totalLen <= maxIDATChunk {
		var idatHdr [10]byte
		binary.BigEndian.PutUint32(idatHdr[:4], uint32(totalLen))
		copy(idatHdr[4:8], "IDAT")
		idatHdr[8] = zlibHdr[0]
		idatHdr[9] = zlibHdr[1]
		crc := crc32.NewIEEE()
		_, _ = crc.Write(idatHdr[4:10])
		if _, err := w.Write(idatHdr[:]); err != nil {
			return err
		}
		for _, res := range results {
			data := res.state.buf.Bytes()
			_, _ = crc.Write(data)
			if _, err := w.Write(data); err != nil {
				return err
			}
		}
		var tail [8]byte
		binary.BigEndian.PutUint32(tail[:4], combinedAdler)
		_, _ = crc.Write(tail[:4])
		binary.BigEndian.PutUint32(tail[4:8], crc.Sum32())
		if _, err := w.Write(tail[:]); err != nil {
			return err
		}
	} else {
		if err := writePNGChunk(w, "IDAT", zlibHdr[:]); err != nil {
			return err
		}
		for _, res := range results {
			data := res.state.buf.Bytes()
			for len(data) > 0 {
				n := min(len(data), maxIDATChunk)
				if err := writePNGChunk(w, "IDAT", data[:n]); err != nil {
					return err
				}
				data = data[n:]
			}
		}
		var adlerBuf [4]byte
		binary.BigEndian.PutUint32(adlerBuf[:], combinedAdler)
		if err := writePNGChunk(w, "IDAT", adlerBuf[:]); err != nil {
			return err
		}
	}
	iend := [12]byte{0, 0, 0, 0, 'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82}
	_, err := w.Write(iend[:])
	return err
}

// pngImageOpaque 按4像素展开快速检查RGBA或NRGBA图像是否全不透明
// 入参: pix 像素切片, width 宽度, height 高度, stride 行字节跨度
// 返回: bool 是否所有像素Alpha均为255
func pngImageOpaque(pix []byte, width, height, stride int) bool {
	rowBytes := width * 4
	for y := 0; y < height; y++ {
		row := pix[y*stride : y*stride+rowBytes]
		i := 0
		for ; i+16 <= rowBytes; i += 16 {
			if row[i+3]&row[i+7]&row[i+11]&row[i+15] != 255 {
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
	crc := crc32.NewIEEE()
	_, _ = crc.Write(hdr[4:8])
	_, _ = crc.Write(payload)
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	if len(payload) > 0 {
		if _, err := w.Write(payload); err != nil {
			return err
		}
	}
	var sum [4]byte
	binary.BigEndian.PutUint32(sum[:], crc.Sum32())
	_, err := w.Write(sum[:])
	return err
}

// acquirePNGFlate 从池借用指定级别的DEFLATE压缩器
// 入参: level 压缩级别, w 目标流
// 返回: *flate.Writer 压缩器
func acquirePNGFlate(level int, w io.Writer) *flate.Writer {
	if v := pngFlatePools[level].Get(); v != nil {
		fw := v.(*flate.Writer)
		fw.Reset(w)
		return fw
	}
	fw, _ := flate.NewWriter(w, level)
	return fw
}

// releasePNGFlate 归还DEFLATE压缩器至对象池
// 入参: level 压缩级别, fw 压缩器
func releasePNGFlate(level int, fw *flate.Writer) {
	fw.Reset(io.Discard)
	pngFlatePools[level].Put(fw)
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

// packPNGRow 将RGBA或NRGBA扫描行打包为PNG无损像素行，并对半透明预乘像素执行精确反预乘
// 入参: dst 输出扫描行, src 源4字节像素行, opaque 是否全不透明, premul 源像素是否预乘
func packPNGRow(dst, src []byte, opaque, premul bool) {
	if opaque {
		n := len(src)
		di, si := 0, 0
		for ; si+16 <= n; si += 16 {
			s := src[si : si+16]
			d := dst[di : di+12]
			d[0], d[1], d[2] = s[0], s[1], s[2]
			d[3], d[4], d[5] = s[4], s[5], s[6]
			d[6], d[7], d[8] = s[8], s[9], s[10]
			d[9], d[10], d[11] = s[12], s[13], s[14]
			di += 12
		}
		for ; si < n; si += 4 {
			dst[di] = src[si]
			dst[di+1] = src[si+1]
			dst[di+2] = src[si+2]
			di += 3
		}
		return
	}
	if !premul {
		copy(dst, src)
		return
	}
	for si := 0; si < len(src); si += 4 {
		a := src[si+3]
		if a == 255 {
			dst[si] = src[si]
			dst[si+1] = src[si+1]
			dst[si+2] = src[si+2]
			dst[si+3] = 255
		} else if a == 0 {
			dst[si], dst[si+1], dst[si+2], dst[si+3] = 0, 0, 0, 0
		} else {
			au := uint32(a) * 0x101
			r := min(uint32(src[si])*0x101, au)
			g := min(uint32(src[si+1])*0x101, au)
			b := min(uint32(src[si+2])*0x101, au)
			dst[si] = uint8((r * 0xffff / au) >> 8)
			dst[si+1] = uint8((g * 0xffff / au) >> 8)
			dst[si+2] = uint8((b * 0xffff / au) >> 8)
			dst[si+3] = a
		}
	}
}

// filterPNGRow 自适应选择Up或Sub行滤波器，并对完全相同的相邻行执行零开销快速跳过
// 入参: cur 当前行, prev 上一行（首行为nil）, out 带1字节滤镜头的输出缓冲, bpp 每像素字节数
func filterPNGRow(cur, prev, out []byte, bpp int) {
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
	var scoreUp, scoreSub int
	for i := 0; i < n; i += 8 {
		dUp := int(int8(cur[i] - prev[i]))
		if dUp < 0 {
			dUp = -dUp
		}
		scoreUp += dUp
		if i >= bpp {
			dSub := int(int8(cur[i] - cur[i-bpp]))
			if dSub < 0 {
				dSub = -dSub
			}
			scoreSub += dSub
		}
	}
	if scoreUp <= scoreSub {
		out[0] = 2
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
}
