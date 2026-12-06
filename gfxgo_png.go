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
	"hash/adler32"
	"hash/crc32"
	"image"
	"image/png"
	"io"
	"runtime"
	"sync"
)

// pngAdlerMod 定义Adler-32校验和模数
const pngAdlerMod = 65521

// pngFlatePools 按DEFLATE压缩级别缓存并复用压缩器实例
var pngFlatePools [10]sync.Pool

// PNGTextChunk 定义写入PNG文件的tEXt元数据块
type PNGTextChunk struct {
	Keyword string
	Text    string
}

// PNGEncodeOptions 定义无损并行PNG编码参数，CompressionLevel为零时默认采用级别5，Workers非正时按核数自动切分条带
type PNGEncodeOptions struct {
	CompressionLevel int
	Workers          int
	TextChunks       []PNGTextChunk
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
	opaque := true
	for y := 0; y < height && opaque; y++ {
		row := pix[y*stride : y*stride+width*4]
		for i := 3; i < len(row); i += 4 {
			if row[i] != 255 {
				opaque = false
				break
			}
		}
	}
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
		data   []byte
		adler  uint32
		rawLen int64
		err    error
	}
	rowLen := width * bpp
	encodeStripe := func(startY, endY int, isLast bool) stripeResult {
		var buf bytes.Buffer
		est := (endY - startY) * rowLen / 4
		if est > 0 {
			buf.Grow(est)
		}
		fw := acquirePNGFlate(level, &buf)
		defer releasePNGFlate(level, fw)
		raw := make([]byte, rowLen)
		prev := make([]byte, rowLen)
		out := make([]byte, rowLen+1)
		hasPrev := false
		if startY > 0 {
			packPNGRow(prev, pix[(startY-1)*stride:(startY-1)*stride+width*4], opaque, premul)
			hasPrev = true
		}
		h := adler32.New()
		var rawBytes int64
		for y := startY; y < endY; y++ {
			if (y-startY)&63 == 0 {
				if err := ctx.Err(); err != nil {
					return stripeResult{err: err}
				}
			}
			packPNGRow(raw, pix[y*stride:y*stride+width*4], opaque, premul)
			var pSlice []byte
			if hasPrev {
				pSlice = prev
			}
			filterPNGRow(raw, pSlice, out, bpp)
			copy(prev, raw)
			hasPrev = true
			if _, err := fw.Write(out); err != nil {
				return stripeResult{err: err}
			}
			_, _ = h.Write(out)
			rawBytes += int64(len(out))
		}
		if isLast {
			if err := fw.Close(); err != nil {
				return stripeResult{err: err}
			}
		} else {
			if err := fw.Flush(); err != nil {
				return stripeResult{err: err}
			}
		}
		return stripeResult{data: buf.Bytes(), adler: h.Sum32(), rawLen: rawBytes}
	}
	results := make([]stripeResult, workers)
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
		totalLen += int64(len(res.data))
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
			_, _ = crc.Write(res.data)
			if _, err := w.Write(res.data); err != nil {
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
			data := res.data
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
		di := 0
		for si := 0; si < len(src); si += 4 {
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
	if prev == nil {
		out[0] = 1
		copy(out[1:1+bpp], cur[:bpp])
		for i := bpp; i < n; i++ {
			out[1+i] = cur[i] - cur[i-bpp]
		}
		return
	}
	var scoreUp, scoreSub int
	for i := 0; i < n; i += 4 {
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
		for i := 0; i < n; i++ {
			out[1+i] = cur[i] - prev[i]
		}
		return
	}
	out[0] = 1
	copy(out[1:1+bpp], cur[:bpp])
	for i := bpp; i < n; i++ {
		out[1+i] = cur[i] - cur[i-bpp]
	}
}
