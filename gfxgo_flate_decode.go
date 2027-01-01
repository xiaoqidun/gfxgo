// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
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
	"errors"
	"io"
	"math"
	"math/bits"
	"sync"
)

// RFC 1951解码表与滑动窗口参数
const (
	flateDecLitBits    = 10
	flateDecLitMask    = (1 << flateDecLitBits) - 1
	flateDecLitTabSize = 2048
	flateDecDistBits   = 9
	flateDecDistMask   = (1 << flateDecDistBits) - 1
	flateDecDistTabSz  = 1536
	flateDecCodeBits   = 7
	flateDecCodeMask   = (1 << flateDecCodeBits) - 1
	flateDecWindowSize = 32768
	flateDecOutBufSize = 65536
	flateDecInBufSize  = 16384
	flateDecKindShift  = 9
	flateDecKindMask   = 7
	flateDecExtraShift = 5
	flateDecExtraMask  = 15
	flateDecLenMask    = 31
	flateDecKindInv    = 0
	flateDecKindLit    = 1
	flateDecKindEOB    = 2
	flateDecKindLen    = 3
	flateDecKindDist   = 4
	flateDecKindSub    = 5
	flateDecFastLitBit = uint32(1) << 31
	flateDecStepBlock  = 0
	flateDecStepStored = 1
	flateDecStepHuff   = 2
	flateDecStepDone   = 3
)

// 预定义RFC 1951解码错误、常量查找表与全局解码器热池
var (
	errFlateCorrupt      = errors.New("corrupt deflate stream")
	errZlibHeader        = errors.New("invalid zlib header")
	errZlibChecksum      = errors.New("invalid zlib checksum")
	errZlibDictionary    = errors.New("unsupported zlib preset dictionary")
	flateDecLenBase      = [29]uint16{3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258}
	flateDecLenExtra     = [29]uint8{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0}
	flateDecDistBase     = [30]uint16{1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577}
	flateDecDistExtra    = [30]uint8{0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13}
	flateDecCodeOrder    = [19]uint8{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}
	flateFixedLitTab     [flateDecLitTabSize]uint32
	flateFixedDistTab    [flateDecDistTabSz]uint32
	flateGlobalDecPool   sync.Pool
	zlibReaderGlobalPool sync.Pool
)

// FlateReader 实现严格遵循RFC 1951的零依赖高速DEFLATE流式解压器，采用64-bit无分支补位、两级查表与SIMD宽字LZ77/RLE拷贝
type FlateReader struct {
	src       io.Reader
	in        [flateDecInBufSize + 16]byte
	inPos     int
	inEnd     int
	srcEOF    bool
	bits      uint64
	nbits     uint
	out       [flateDecOutBufSize + 32]byte
	outRead   int
	outWrite  int
	histTotal uint64
	step      int
	finalBlk  bool
	storedRem int
	useFixed  bool
	litTab    [flateDecLitTabSize]uint32
	distTab   [flateDecDistTabSz]uint32
	codeTab   [128]uint32
	lengths   [320]uint8
	err       error
}

// ZlibReader 实现严格遵循RFC 1950的高速zlib流式解压器，内置SIMD加速Adler-32校验与FlateReader核心
type ZlibReader struct {
	fr        *FlateReader
	adler     uint32
	adlerPos  int
	eof       bool
	checked   bool
	err       error
	ownsFlate bool
}

// init 预构建RFC 1951固定Huffman解码查找表
func init() {
	var litLens [288]uint8
	for i := 0; i < 144; i++ {
		litLens[i] = 8
	}
	for i := 144; i < 256; i++ {
		litLens[i] = 9
	}
	for i := 256; i < 280; i++ {
		litLens[i] = 7
	}
	for i := 280; i < 288; i++ {
		litLens[i] = 8
	}
	_ = buildFlateLitTable(litLens[:], &flateFixedLitTab)
	var distLens [32]uint8
	for i := range distLens {
		distLens[i] = 5
	}
	_ = buildFlateDistTable(distLens[:], &flateFixedDistTab)
}

// NewFlateReader 创建严格遵循RFC 1951的高速DEFLATE流式解压器
// 入参: r 压缩数据输入流
// 返回: *FlateReader 解压器实例
func NewFlateReader(r io.Reader) *FlateReader {
	fr := &FlateReader{}
	_ = fr.Reset(r, nil)
	return fr
}

// AcquireFlateReader 从无锁复用池借出并初始化高速DEFLATE流式解压器
// 入参: r 压缩数据输入流
// 返回: *FlateReader 解压器实例
func AcquireFlateReader(r io.Reader) *FlateReader {
	var fr *FlateReader
	if v := flateGlobalDecPool.Get(); v != nil {
		fr = v.(*FlateReader)
	} else {
		fr = &FlateReader{}
	}
	_ = fr.Reset(r, nil)
	return fr
}

// ReleaseFlateReader 解绑输入流并归还FlateReader至无锁复用池
// 入参: fr 解压器实例
func ReleaseFlateReader(fr *FlateReader) {
	if fr == nil {
		return
	}
	fr.src = nil
	fr.err = nil
	flateGlobalDecPool.Put(fr)
}

// NewZlibReader 创建严格遵循RFC 1950的高速zlib流式解压器并校验头部
// 入参: r zlib压缩数据输入流
// 返回: *ZlibReader 解压器实例, error 头部或读取错误
func NewZlibReader(r io.Reader) (*ZlibReader, error) {
	zr := &ZlibReader{fr: NewFlateReader(nil)}
	if err := zr.Reset(r); err != nil {
		return nil, err
	}
	return zr, nil
}

// AcquireZlibReader 从复用池借出并初始化高速zlib流式解压器
// 入参: r zlib压缩数据输入流
// 返回: *ZlibReader 解压器实例, error 头部或读取错误
func AcquireZlibReader(r io.Reader) (*ZlibReader, error) {
	var zr *ZlibReader
	if v := zlibReaderGlobalPool.Get(); v != nil {
		zr = v.(*ZlibReader)
	} else {
		zr = &ZlibReader{}
	}
	if zr.fr == nil {
		zr.fr = AcquireFlateReader(nil)
		zr.ownsFlate = true
	}
	if err := zr.Reset(r); err != nil {
		ReleaseZlibReader(zr)
		return nil, err
	}
	return zr, nil
}

// ReleaseZlibReader 解绑输入流并归还ZlibReader及其内部FlateReader至复用池
// 入参: zr 解压器实例
func ReleaseZlibReader(zr *ZlibReader) {
	if zr == nil {
		return
	}
	if zr.fr != nil {
		if zr.ownsFlate {
			ReleaseFlateReader(zr.fr)
			zr.ownsFlate = false
		}
		zr.fr = nil
	}
	zr.err = nil
	zlibReaderGlobalPool.Put(zr)
}

// DecompressFlateAppend 将RFC 1951 DEFLATE压缩字节切片src高速解压并追加至dst返回
// 入参: dst 目标前缀切片（可为nil）, src 原始DEFLATE压缩字节
// 返回: []byte 追加解压结果后的切片, error 解压或格式错误
func DecompressFlateAppend(dst, src []byte) ([]byte, error) {
	return DecompressFlateLimit(dst, src, 0)
}

// DecompressFlateLimit 将RFC 1951 DEFLATE压缩字节切片src高速解压并追加至dst返回，支持可选最大输出字节限制
// 入参: dst 目标前缀切片（可为nil）, src 原始DEFLATE压缩字节, maxOut 本次解压允许追加的最大字节数(<=0表示不限制)
// 返回: []byte 追加解压结果后的切片, error 超限返回ErrLimit，其余返回解压或格式错误
func DecompressFlateLimit(dst, src []byte, maxOut int64) ([]byte, error) {
	fr := AcquireFlateReader(nil)
	out, _, err := fr.decompressSliceLimit(dst, src, maxOut)
	ReleaseFlateReader(fr)
	return out, err
}

// DecompressZlibAppend 将RFC 1950 zlib压缩字节切片src高速解压、执行SIMD Adler-32校验并追加至dst返回
// 入参: dst 目标前缀切片（可为nil）, src 原始zlib压缩字节
// 返回: []byte 追加解压结果后的切片, error 头部、校验和或格式错误
func DecompressZlibAppend(dst, src []byte) ([]byte, error) {
	return DecompressZlibLimit(dst, src, 0)
}

// DecompressZlibLimit 将RFC 1950 zlib压缩字节切片src高速解压、执行SIMD Adler-32校验并追加至dst返回，支持可选最大输出字节限制
// 入参: dst 目标前缀切片（可为nil）, src 原始zlib压缩字节, maxOut 本次解压允许追加的最大字节数(<=0表示不限制)
// 返回: []byte 追加解压结果后的切片, error 超限返回ErrLimit，其余返回头部、校验和或格式错误
func DecompressZlibLimit(dst, src []byte, maxOut int64) ([]byte, error) {
	if len(src) < 6 {
		return dst, io.ErrUnexpectedEOF
	}
	cmf, flg := src[0], src[1]
	if cmf&0x0F != 8 || cmf>>4 > 7 || (uint16(cmf)<<8|uint16(flg))%31 != 0 {
		return dst, errZlibHeader
	}
	if flg&0x20 != 0 {
		return dst, errZlibDictionary
	}
	start := len(dst)
	fr := AcquireFlateReader(nil)
	out, consumed, err := fr.decompressSliceLimit(dst, src[2:], maxOut)
	ReleaseFlateReader(fr)
	if err != nil {
		return out, err
	}
	tail := src[2+consumed:]
	if len(tail) < 4 {
		return out, io.ErrUnexpectedEOF
	}
	want := binary.BigEndian.Uint32(tail[:4])
	got := simdAdler32Update(1, out[start:])
	if got != want {
		return out, errZlibChecksum
	}
	return out, nil
}

// buildFlateCodeTable 构建动态头19符号码长Huffman单级7-bit查找表
// 入参: lens 19个码长数组, tab 目标128项查找表
// 返回: error 码表溢出或不完整错误
func buildFlateCodeTable(lens []uint8, tab *[128]uint32) error {
	var count [8]int
	total := 0
	for _, l := range lens {
		if l > flateDecCodeBits {
			return errFlateCorrupt
		}
		if l > 0 {
			count[l]++
			total++
		}
	}
	if total == 0 {
		return errFlateCorrupt
	}
	left := 1
	for l := 1; l <= flateDecCodeBits; l++ {
		left = (left << 1) - count[l]
		if left < 0 {
			return errFlateCorrupt
		}
	}
	if left != 0 && !(total == 1 && count[1] == 1) {
		return errFlateCorrupt
	}
	var nextCode [8]uint16
	code := uint16(0)
	for l := 1; l <= flateDecCodeBits; l++ {
		code = (code + uint16(count[l-1])) << 1
		nextCode[l] = code
	}
	clear(tab[:])
	for sym, l := range lens {
		if l == 0 {
			continue
		}
		c := nextCode[l]
		nextCode[l]++
		rev := bits.Reverse16(c) >> (16 - l)
		step := 1 << l
		entry := (uint32(sym) << 16) | uint32(l)
		for idx := int(rev); idx < 128; idx += step {
			tab[idx] = entry
		}
	}
	return nil
}

// buildFlateLitTable 构建字面量/长度两级Huffman查找表（10-bit主表+动态子表）
// 入参: lens 各符号码长切片, tab 目标查找表
// 返回: error 码表非法错误
func buildFlateLitTable(lens []uint8, tab *[flateDecLitTabSize]uint32) error {
	if len(lens) <= 256 || lens[256] == 0 {
		return errFlateCorrupt
	}
	var count [16]int
	total := 0
	for _, l := range lens {
		if l > 15 {
			return errFlateCorrupt
		}
		if l > 0 {
			count[l]++
			total++
		}
	}
	left := 1
	for l := 1; l <= 15; l++ {
		left = (left << 1) - count[l]
		if left < 0 {
			return errFlateCorrupt
		}
	}
	if left != 0 && !(total == 1 && count[1] == 1) {
		return errFlateCorrupt
	}
	var nextCode [16]uint16
	code := uint16(0)
	for l := 1; l <= 15; l++ {
		code = (code + uint16(count[l-1])) << 1
		nextCode[l] = code
	}
	clear(tab[:1<<flateDecLitBits])
	var subMax [1 << flateDecLitBits]uint8
	var revCodes [288]uint16
	for sym, l := range lens {
		if l == 0 {
			continue
		}
		c := nextCode[l]
		nextCode[l]++
		rev := bits.Reverse16(c) >> (16 - l)
		revCodes[sym] = rev
		if l > flateDecLitBits {
			pref := rev & flateDecLitMask
			if l > subMax[pref] {
				subMax[pref] = l
			}
		}
	}
	subOff := 1 << flateDecLitBits
	for pref, ml := range subMax {
		if ml == 0 {
			continue
		}
		sb := uint32(ml - flateDecLitBits)
		sz := 1 << sb
		if subOff+sz > len(tab) {
			return errFlateCorrupt
		}
		clear(tab[subOff : subOff+sz])
		tab[pref] = (uint32(subOff) << 16) | (flateDecKindSub << flateDecKindShift) | (sb << flateDecExtraShift) | flateDecLitBits
		subOff += sz
	}
	for sym, l := range lens {
		if l == 0 {
			continue
		}
		var entry uint32
		switch {
		case sym < 256:
			entry = (uint32(sym) << 16) | (flateDecKindLit << flateDecKindShift)
		case sym == 256:
			entry = flateDecKindEOB << flateDecKindShift
		case sym <= 285:
			li := sym - 257
			entry = (uint32(flateDecLenBase[li]) << 16) | (flateDecKindLen << flateDecKindShift) | (uint32(flateDecLenExtra[li]) << flateDecExtraShift)
		default:
			entry = 0
		}
		rev := int(revCodes[sym])
		if l <= flateDecLitBits {
			if entry != 0 {
				entry |= uint32(l)
				if sym < 256 {
					entry |= flateDecFastLitBit
				}
			}
			step := 1 << l
			for idx := rev; idx < 1<<flateDecLitBits; idx += step {
				tab[idx] = entry
			}
		} else {
			root := tab[rev&flateDecLitMask]
			base := int(root >> 16)
			sb := (root >> flateDecExtraShift) & flateDecExtraMask
			subLen := uint32(l - flateDecLitBits)
			if entry != 0 {
				entry |= subLen
			}
			step := 1 << subLen
			lim := 1 << sb
			for idx := rev >> flateDecLitBits; idx < lim; idx += step {
				tab[base+idx] = entry
			}
		}
	}
	return nil
}

// buildFlateDistTable 构建距离两级Huffman查找表（9-bit主表+动态子表），兼容RFC 1951空树与单符号树
// 入参: lens 距离符号码长切片, tab 目标查找表
// 返回: error 码表非法错误
func buildFlateDistTable(lens []uint8, tab *[flateDecDistTabSz]uint32) error {
	var count [16]int
	total := 0
	for _, l := range lens {
		if l > 15 {
			return errFlateCorrupt
		}
		if l > 0 {
			count[l]++
			total++
		}
	}
	if total == 0 {
		clear(tab[:1<<flateDecDistBits])
		return nil
	}
	left := 1
	for l := 1; l <= 15; l++ {
		left = (left << 1) - count[l]
		if left < 0 {
			return errFlateCorrupt
		}
	}
	if left != 0 && !(total == 1 && count[1] == 1) {
		return errFlateCorrupt
	}
	var nextCode [16]uint16
	code := uint16(0)
	for l := 1; l <= 15; l++ {
		code = (code + uint16(count[l-1])) << 1
		nextCode[l] = code
	}
	clear(tab[:1<<flateDecDistBits])
	var subMax [1 << flateDecDistBits]uint8
	var revCodes [32]uint16
	for sym, l := range lens {
		if l == 0 {
			continue
		}
		c := nextCode[l]
		nextCode[l]++
		rev := bits.Reverse16(c) >> (16 - l)
		revCodes[sym] = rev
		if l > flateDecDistBits {
			pref := rev & flateDecDistMask
			if l > subMax[pref] {
				subMax[pref] = l
			}
		}
	}
	subOff := 1 << flateDecDistBits
	for pref, ml := range subMax {
		if ml == 0 {
			continue
		}
		sb := uint32(ml - flateDecDistBits)
		sz := 1 << sb
		if subOff+sz > len(tab) {
			return errFlateCorrupt
		}
		clear(tab[subOff : subOff+sz])
		tab[pref] = (uint32(subOff) << 16) | (flateDecKindSub << flateDecKindShift) | (sb << flateDecExtraShift) | flateDecDistBits
		subOff += sz
	}
	for sym, l := range lens {
		if l == 0 {
			continue
		}
		var entry uint32
		if sym < 30 {
			entry = (uint32(flateDecDistBase[sym]) << 16) | (flateDecKindDist << flateDecKindShift) | (uint32(flateDecDistExtra[sym]) << flateDecExtraShift)
		}
		rev := int(revCodes[sym])
		if l <= flateDecDistBits {
			if entry != 0 {
				entry |= uint32(l)
			}
			step := 1 << l
			for idx := rev; idx < 1<<flateDecDistBits; idx += step {
				tab[idx] = entry
			}
		} else {
			root := tab[rev&flateDecDistMask]
			base := int(root >> 16)
			sb := (root >> flateDecExtraShift) & flateDecExtraMask
			subLen := uint32(l - flateDecDistBits)
			if entry != 0 {
				entry |= subLen
			}
			step := 1 << subLen
			lim := 1 << sb
			for idx := rev >> flateDecDistBits; idx < lim; idx += step {
				tab[base+idx] = entry
			}
		}
	}
	return nil
}

// copyFlateMatchFast 在输出缓冲末尾至少有16字节余量时融合短匹配宽字与长匹配向量化拷贝展开LZ77/RLE
// 入参: buf 输出切片（len需大于等于w+matchLen+16）, w 当前写入偏移, dist 回溯距离, matchLen 匹配长度
func copyFlateMatchFast(buf []byte, w, dist, matchLen int) {
	if dist >= matchLen {
		src := w - dist
		if matchLen <= 8 {
			binary.LittleEndian.PutUint64(buf[w:], binary.LittleEndian.Uint64(buf[src:]))
			return
		}
		if matchLen <= 16 {
			binary.LittleEndian.PutUint64(buf[w:], binary.LittleEndian.Uint64(buf[src:]))
			binary.LittleEndian.PutUint64(buf[w+8:], binary.LittleEndian.Uint64(buf[src+8:]))
			return
		}
		copy(buf[w:w+matchLen], buf[src:src+matchLen])
		return
	}
	end := w + matchLen
	if dist >= 8 {
		if dist >= 16 && matchLen >= 48 {
			copy(buf[w:w+dist], buf[w-dist:w])
			copied := dist
			for copied < matchLen {
				n := min(copied, matchLen-copied)
				copy(buf[w+copied:w+copied+n], buf[w:w+n])
				copied += n
			}
			return
		}
		src := w - dist
		for w < end {
			binary.LittleEndian.PutUint64(buf[w:], binary.LittleEndian.Uint64(buf[src:]))
			w += 8
			src += 8
		}
		return
	}
	switch dist {
	case 1:
		v := uint64(buf[w-1]) * 0x0101010101010101
		if matchLen <= 16 {
			binary.LittleEndian.PutUint64(buf[w:], v)
			binary.LittleEndian.PutUint64(buf[w+8:], v)
			return
		}
		for w+32 <= end {
			binary.LittleEndian.PutUint64(buf[w:], v)
			binary.LittleEndian.PutUint64(buf[w+8:], v)
			binary.LittleEndian.PutUint64(buf[w+16:], v)
			binary.LittleEndian.PutUint64(buf[w+24:], v)
			w += 32
		}
		for w < end {
			binary.LittleEndian.PutUint64(buf[w:], v)
			w += 8
		}
	case 2:
		v := uint64(binary.LittleEndian.Uint16(buf[w-2:]))
		v |= v << 16
		v |= v << 32
		for w < end {
			binary.LittleEndian.PutUint64(buf[w:], v)
			w += 8
		}
	case 4:
		v := uint64(binary.LittleEndian.Uint32(buf[w-4:]))
		v |= v << 32
		for w < end {
			binary.LittleEndian.PutUint64(buf[w:], v)
			w += 8
		}
	default:
		src := w - dist
		for w < end {
			buf[w] = buf[src]
			w++
			src++
		}
	}
}

// copyFlateMatchSafe 在临近切片末尾时执行不越界的安全LZ77匹配拷贝
// 入参: buf 输出切片, w 当前写入偏移, dist 回溯距离, matchLen 匹配长度
func copyFlateMatchSafe(buf []byte, w, dist, matchLen int) {
	if dist >= matchLen {
		copy(buf[w:w+matchLen], buf[w-dist:w-dist+matchLen])
		return
	}
	src := w - dist
	for i := range matchLen {
		buf[w+i] = buf[src+i]
	}
}

// Reset 重置FlateReader至新输入流与可选32KB预设历史字典，兼容compress/flate.Resetter
// 入参: r 压缩输入流, dict 可选预设字典字节
// 返回: error 恒为nil
func (f *FlateReader) Reset(r io.Reader, dict []byte) error {
	f.src = r
	f.inPos = 0
	f.inEnd = 0
	f.srcEOF = r == nil
	f.bits = 0
	f.nbits = 0
	f.outRead = 0
	f.outWrite = 0
	f.histTotal = 0
	f.step = flateDecStepBlock
	f.finalBlk = false
	f.storedRem = 0
	f.useFixed = false
	f.err = nil
	if len(dict) > 0 {
		if len(dict) > flateDecWindowSize {
			dict = dict[len(dict)-flateDecWindowSize:]
		}
		copy(f.out[:len(dict)], dict)
		f.outRead = len(dict)
		f.outWrite = len(dict)
		f.histTotal = uint64(len(dict))
	}
	return nil
}

// Read 从DEFLATE流解压读取最多len(p)字节
// 入参: p 目标输出缓冲
// 返回: int 实际读取字节数, error io.EOF或解压错误
func (f *FlateReader) Read(p []byte) (int, error) {
	if f == nil {
		return 0, ErrInvalid
	}
	for {
		if f.outRead < f.outWrite {
			n := copy(p, f.out[f.outRead:f.outWrite])
			f.outRead += n
			if f.outRead == f.outWrite && f.err != nil {
				return n, f.err
			}
			return n, nil
		}
		if f.err != nil {
			return 0, f.err
		}
		f.slideOutWindow()
		f.decodeStep()
	}
}

// WriteTo 将DEFLATE流零中间缓冲直接写入w，加速io.Copy路径
// 入参: w 目标写入流
// 返回: int64 写入总字节数, error 写入或解压错误
func (f *FlateReader) WriteTo(w io.Writer) (int64, error) {
	if f == nil || w == nil {
		return 0, ErrInvalid
	}
	var total int64
	for {
		if f.outRead < f.outWrite {
			n, err := w.Write(f.out[f.outRead:f.outWrite])
			f.outRead += n
			total += int64(n)
			if err != nil {
				return total, err
			}
			if f.outRead < f.outWrite {
				return total, io.ErrShortWrite
			}
		}
		if f.err != nil {
			if f.err == io.EOF {
				return total, nil
			}
			return total, f.err
		}
		f.slideOutWindow()
		f.decodeStep()
	}
}

// Close 关闭FlateReader并清理底层状态
// 返回: error 历史非EOF错误
func (f *FlateReader) Close() error {
	if f == nil {
		return nil
	}
	if f.err == io.EOF {
		return nil
	}
	return f.err
}

// DecompressAppend 使用当前独占FlateReader将RFC 1951 DEFLATE字节切片高速解压并追加至dst返回
// 入参: dst 目标前缀切片（可为nil）, src 原始DEFLATE压缩字节
// 返回: []byte 追加解压结果后的切片, error 解压或格式错误
func (f *FlateReader) DecompressAppend(dst, src []byte) ([]byte, error) {
	return f.DecompressAppendLimit(dst, src, 0)
}

// DecompressAppendLimit 使用当前独占FlateReader将RFC 1951 DEFLATE字节切片高速解压并追加至dst返回，支持可选最大输出字节限制
// 入参: dst 目标前缀切片（可为nil）, src 原始DEFLATE压缩字节, maxOut 本次解压允许追加的最大字节数(<=0表示不限制)
// 返回: []byte 追加解压结果后的切片, error 超限返回ErrLimit，其余返回解压或格式错误
func (f *FlateReader) DecompressAppendLimit(dst, src []byte, maxOut int64) ([]byte, error) {
	if f == nil {
		return dst, ErrInvalid
	}
	out, _, err := f.decompressSliceLimit(dst, src, maxOut)
	return out, err
}

// Reset 重置ZlibReader至新zlib输入流并验证2字节RFC 1950头部
// 入参: r zlib压缩输入流
// 返回: error 头部或读取错误
func (z *ZlibReader) Reset(r io.Reader) error {
	if z == nil || r == nil {
		return ErrInvalid
	}
	z.adler = 1
	z.adlerPos = 0
	z.eof = false
	z.checked = false
	z.err = nil
	if z.fr == nil {
		z.fr = AcquireFlateReader(nil)
		z.ownsFlate = true
	}
	var hdr [2]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		z.err = err
		return err
	}
	cmf, flg := hdr[0], hdr[1]
	if cmf&0x0F != 8 || cmf>>4 > 7 || (uint16(cmf)<<8|uint16(flg))%31 != 0 {
		z.err = errZlibHeader
		return errZlibHeader
	}
	if flg&0x20 != 0 {
		z.err = errZlibDictionary
		return errZlibDictionary
	}
	_ = z.fr.Reset(r, nil)
	return nil
}

// readPNGLine 直接从底层DEFLATE输出窗口读取单行PNG滤波数据，FilterNone且命中窗内数据时零拷贝返回只读视图，并按32KB滑窗批量更新Adler-32
// 入参: dst 长度为rowBytes+1的备用行缓冲（非None行或跨窗行写入此切片）
// 返回: []byte 本行滤波数据视图, bool 是否直接引用内部只读窗口(FilterNone零拷贝), error 读取或解压错误
func (z *ZlibReader) readPNGLine(dst []byte) ([]byte, bool, error) {
	f := z.fr
	need := len(dst)
	if f.outWrite-f.outRead >= need {
		p := f.outRead
		f.outRead = p + need
		if f.out[p] == 0 {
			return f.out[p : p+need], true, nil
		}
		copy(dst, f.out[p:p+need])
		return dst, false, nil
	}
	off := 0
	for off < need {
		if f.outRead < f.outWrite {
			n := copy(dst[off:], f.out[f.outRead:f.outWrite])
			f.outRead += n
			off += n
			if off == need {
				break
			}
		}
		if z.adlerPos < f.outRead {
			z.adler = simdAdler32Update(z.adler, f.out[z.adlerPos:f.outRead])
			z.adlerPos = f.outRead
		}
		if f.err != nil {
			if f.err == io.EOF {
				return nil, false, io.ErrUnexpectedEOF
			}
			z.err = f.err
			return nil, false, f.err
		}
		f.slideOutWindow()
		z.adlerPos = f.outRead
		f.decodeStep()
	}
	return dst, false, nil
}

// finishPNG 完成行直读后的剩余Adler-32批量校验并确认zlib流精确到达EOF且校验尾合法
// 返回: error 校验或流尾异常错误
func (z *ZlibReader) finishPNG() error {
	if z.err != nil {
		return z.err
	}
	f := z.fr
	if z.adlerPos < f.outRead {
		z.adler = simdAdler32Update(z.adler, f.out[z.adlerPos:f.outRead])
		z.adlerPos = f.outRead
	}
	if f.outRead < f.outWrite {
		return errPNGCorrupt
	}
	for f.err == nil {
		f.slideOutWindow()
		z.adlerPos = f.outRead
		f.decodeStep()
		if f.outRead < f.outWrite {
			return errPNGCorrupt
		}
	}
	if f.err != io.EOF {
		z.err = f.err
		return f.err
	}
	z.eof = true
	if !z.checked {
		z.checked = true
		f.alignToByte()
		var tail [4]byte
		if !f.readAlignedBytes(tail[:]) {
			z.err = io.ErrUnexpectedEOF
			return z.err
		}
		if z.adler != binary.BigEndian.Uint32(tail[:]) {
			z.err = errZlibChecksum
			return z.err
		}
	}
	return nil
}

// Read 从zlib流解压读取数据并在流尾校验Adler-32校验和
// 入参: p 目标输出缓冲
// 返回: int 实际读取字节数, error io.EOF、校验和或解压错误
func (z *ZlibReader) Read(p []byte) (int, error) {
	if z == nil {
		return 0, ErrInvalid
	}
	if z.err != nil {
		return 0, z.err
	}
	if z.eof {
		return 0, io.EOF
	}
	n, err := z.fr.Read(p)
	if n > 0 {
		z.adler = simdAdler32Update(z.adler, p[:n])
	}
	if err == io.EOF {
		z.eof = true
		if !z.checked {
			z.checked = true
			z.fr.alignToByte()
			var tail [4]byte
			if !z.fr.readAlignedBytes(tail[:]) {
				z.err = io.ErrUnexpectedEOF
				return n, z.err
			}
			want := binary.BigEndian.Uint32(tail[:])
			if z.adler != want {
				z.err = errZlibChecksum
				return n, z.err
			}
		}
		return n, io.EOF
	}
	if err != nil {
		z.err = err
		return n, err
	}
	return n, nil
}

// WriteTo 将zlib流零中间缓冲直接写入w并执行SIMD Adler-32校验
// 入参: w 目标写入流
// 返回: int64 写入总字节数, error 写入、校验和或解压错误
func (z *ZlibReader) WriteTo(w io.Writer) (int64, error) {
	if z == nil || w == nil {
		return 0, ErrInvalid
	}
	if z.err != nil {
		return 0, z.err
	}
	if z.eof {
		return 0, nil
	}
	var total int64
	f := z.fr
	for {
		if f.outRead < f.outWrite {
			chunk := f.out[f.outRead:f.outWrite]
			n, err := w.Write(chunk)
			f.outRead += n
			total += int64(n)
			if n > 0 {
				z.adler = simdAdler32Update(z.adler, chunk[:n])
			}
			if err != nil {
				return total, err
			}
			if f.outRead < f.outWrite {
				return total, io.ErrShortWrite
			}
		}
		if f.err != nil {
			if f.err == io.EOF {
				z.eof = true
				if !z.checked {
					z.checked = true
					f.alignToByte()
					var tail [4]byte
					if !f.readAlignedBytes(tail[:]) {
						z.err = io.ErrUnexpectedEOF
						return total, z.err
					}
					want := binary.BigEndian.Uint32(tail[:])
					if z.adler != want {
						z.err = errZlibChecksum
						return total, z.err
					}
				}
				return total, nil
			}
			z.err = f.err
			return total, f.err
		}
		f.slideOutWindow()
		f.decodeStep()
	}
}

// Close 关闭ZlibReader
// 返回: error 历史非EOF错误
func (z *ZlibReader) Close() error {
	if z == nil {
		return nil
	}
	if z.err == io.EOF {
		return nil
	}
	return z.err
}

// DecompressAppend 使用当前独占ZlibReader将RFC 1950 zlib字节切片高速解压、执行SIMD Adler-32校验并追加至dst返回
// 入参: dst 目标前缀切片（可为nil）, src 原始zlib压缩字节
// 返回: []byte 追加解压结果后的切片, error 头部、校验和或格式错误
func (z *ZlibReader) DecompressAppend(dst, src []byte) ([]byte, error) {
	return z.DecompressAppendLimit(dst, src, 0)
}

// DecompressAppendLimit 使用当前独占ZlibReader将RFC 1950 zlib字节切片高速解压、执行SIMD Adler-32校验并追加至dst返回，支持可选最大输出字节限制
// 入参: dst 目标前缀切片（可为nil）, src 原始zlib压缩字节, maxOut 本次解压允许追加的最大字节数(<=0表示不限制)
// 返回: []byte 追加解压结果后的切片, error 超限返回ErrLimit，其余返回头部、校验和或格式错误
func (z *ZlibReader) DecompressAppendLimit(dst, src []byte, maxOut int64) ([]byte, error) {
	if z == nil {
		return dst, ErrInvalid
	}
	if len(src) < 6 {
		return dst, io.ErrUnexpectedEOF
	}
	cmf, flg := src[0], src[1]
	if cmf&0x0F != 8 || cmf>>4 > 7 || (uint16(cmf)<<8|uint16(flg))%31 != 0 {
		return dst, errZlibHeader
	}
	if flg&0x20 != 0 {
		return dst, errZlibDictionary
	}
	if z.fr == nil {
		z.fr = NewFlateReader(nil)
	}
	start := len(dst)
	out, consumed, err := z.fr.decompressSliceLimit(dst, src[2:], maxOut)
	if err != nil {
		return out, err
	}
	tail := src[2+consumed:]
	if len(tail) < 4 {
		return out, io.ErrUnexpectedEOF
	}
	want := binary.BigEndian.Uint32(tail[:4])
	if simdAdler32Update(1, out[start:]) != want {
		return out, errZlibChecksum
	}
	return out, nil
}

// slideOutWindow 在输出缓冲消费完且超过半窗时保留末32KB历史并回移写指针
func (f *FlateReader) slideOutWindow() {
	if f.outWrite <= flateDecWindowSize {
		return
	}
	copy(f.out[:flateDecWindowSize], f.out[f.outWrite-flateDecWindowSize:f.outWrite])
	f.outRead = flateDecWindowSize
	f.outWrite = flateDecWindowSize
}

// fillInput 从底层io.Reader补充输入缓冲至至少minNeed字节
// 入参: minNeed 期望可读字节数
// 返回: bool 是否满足minNeed字节
func (f *FlateReader) fillInput(minNeed int) bool {
	if f.inEnd-f.inPos >= minNeed {
		return true
	}
	if f.inPos > 0 {
		rem := f.inEnd - f.inPos
		if rem > 0 {
			copy(f.in[:rem], f.in[f.inPos:f.inEnd])
		}
		f.inPos = 0
		f.inEnd = rem
	}
	emptyReads := 0
	for f.inEnd-f.inPos < minNeed && !f.srcEOF {
		if f.src == nil {
			f.srcEOF = true
			break
		}
		n, err := f.src.Read(f.in[f.inEnd:flateDecInBufSize])
		f.inEnd += n
		if err != nil {
			if err == io.EOF {
				f.srcEOF = true
			} else {
				f.err = err
				return false
			}
		}
		if n == 0 && !f.srcEOF {
			emptyReads++
			if emptyReads >= 100 {
				f.err = io.ErrNoProgress
				return false
			}
		} else {
			emptyReads = 0
		}
	}
	return f.inEnd-f.inPos >= minNeed
}

// refillBits 将位缓冲补充至尽可能多（至少need位），必要时拉取输入流且严格保持高位清零
// 入参: need 至少需要的比特数
// 返回: bool 是否成功获得足够比特
func (f *FlateReader) refillBits(need uint) bool {
	for f.nbits < need {
		if f.inEnd-f.inPos >= 4 && f.nbits <= 32 {
			f.bits |= uint64(binary.LittleEndian.Uint32(f.in[f.inPos:])) << f.nbits
			f.inPos += 4
			f.nbits += 32
			continue
		}
		if f.inPos >= f.inEnd {
			if !f.fillInput(1) {
				return f.nbits >= need
			}
		}
		for f.nbits <= 56 && f.inPos < f.inEnd {
			f.bits |= uint64(f.in[f.inPos]) << f.nbits
			f.inPos++
			f.nbits += 8
		}
	}
	return f.nbits >= need
}

// readBits 从位流读取n位无符号整数
// 入参: n 比特数(0..24)
// 返回: uint32 数值, bool 是否成功
func (f *FlateReader) readBits(n uint) (uint32, bool) {
	if f.nbits < n && !f.refillBits(n) {
		return 0, false
	}
	v := uint32(f.bits & ((uint64(1) << n) - 1))
	f.bits >>= n
	f.nbits -= n
	return v, true
}

// alignToByte 丢弃当前字节内剩余未对齐比特并把多余整字节退回输入缓冲
func (f *FlateReader) alignToByte() {
	drop := f.nbits & 7
	f.bits >>= drop
	f.nbits -= drop
	extraBytes := int(f.nbits >> 3)
	if extraBytes > 0 && extraBytes <= f.inPos {
		f.inPos -= extraBytes
		f.bits = 0
		f.nbits = 0
	}
}

// readAlignedBytes 在字节对齐状态下读取n个字节到dst
// 入参: dst 目标字节切片
// 返回: bool 是否读取完整
func (f *FlateReader) readAlignedBytes(dst []byte) bool {
	off := 0
	for off < len(dst) && f.nbits >= 8 {
		dst[off] = byte(f.bits)
		f.bits >>= 8
		f.nbits -= 8
		off++
	}
	for off < len(dst) {
		if f.inPos < f.inEnd {
			n := copy(dst[off:], f.in[f.inPos:f.inEnd])
			f.inPos += n
			off += n
			continue
		}
		if !f.fillInput(1) {
			return false
		}
	}
	return true
}

// decodeStep 推进状态机产出下一批解压字节
func (f *FlateReader) decodeStep() {
	for f.outWrite == f.outRead && f.err == nil {
		switch f.step {
		case flateDecStepBlock:
			hdr, ok := f.readBits(3)
			if !ok {
				if f.err == nil {
					f.err = io.ErrUnexpectedEOF
				}
				return
			}
			f.finalBlk = (hdr & 1) != 0
			switch hdr >> 1 {
			case 0:
				f.alignToByte()
				var lenHdr [4]byte
				if !f.readAlignedBytes(lenHdr[:]) {
					if f.err == nil {
						f.err = io.ErrUnexpectedEOF
					}
					return
				}
				blen := binary.LittleEndian.Uint16(lenHdr[0:2])
				nlen := binary.LittleEndian.Uint16(lenHdr[2:4])
				if blen != ^nlen {
					f.err = errFlateCorrupt
					return
				}
				f.storedRem = int(blen)
				if f.storedRem == 0 {
					if f.finalBlk {
						f.step = flateDecStepDone
						f.err = io.EOF
					}
					continue
				}
				f.step = flateDecStepStored
			case 1:
				f.useFixed = true
				f.step = flateDecStepHuff
			case 2:
				if err := f.readDynamicTables(); err != nil {
					f.err = err
					return
				}
				f.useFixed = false
				f.step = flateDecStepHuff
			default:
				f.err = errFlateCorrupt
				return
			}
		case flateDecStepStored:
			avail := flateDecOutBufSize - f.outWrite
			if avail == 0 {
				return
			}
			need := min(f.storedRem, avail)
			if !f.readAlignedBytes(f.out[f.outWrite : f.outWrite+need]) {
				if f.err == nil {
					f.err = io.ErrUnexpectedEOF
				}
				return
			}
			f.outWrite += need
			f.histTotal += uint64(need)
			f.storedRem -= need
			if f.storedRem == 0 {
				if f.finalBlk {
					f.step = flateDecStepDone
					f.err = io.EOF
				} else {
					f.step = flateDecStepBlock
				}
			}
			return
		case flateDecStepHuff:
			f.decodeHuffStream()
			return
		case flateDecStepDone:
			f.err = io.EOF
			return
		}
	}
}

// readDynamicTables 解析RFC 1951动态Huffman块头部并构建字面量/长度与距离解码表
// 返回: error 格式或截断错误
func (f *FlateReader) readDynamicTables() error {
	hdr, ok := f.readBits(14)
	if !ok {
		if f.err != nil {
			return f.err
		}
		return io.ErrUnexpectedEOF
	}
	hlit := int(hdr&0x1F) + 257
	hdist := int((hdr>>5)&0x1F) + 1
	hclen := int((hdr>>10)&0x0F) + 4
	if hlit > 286 || hdist > 30 {
		return errFlateCorrupt
	}
	var codeLens [19]uint8
	for i := range hclen {
		v, ok := f.readBits(3)
		if !ok {
			if f.err != nil {
				return f.err
			}
			return io.ErrUnexpectedEOF
		}
		codeLens[flateDecCodeOrder[i]] = uint8(v)
	}
	if err := buildFlateCodeTable(codeLens[:], &f.codeTab); err != nil {
		return err
	}
	total := hlit + hdist
	i := 0
	for i < total {
		if f.nbits < flateDecCodeBits {
			_ = f.refillBits(flateDecCodeBits)
		}
		if f.nbits == 0 {
			if f.err != nil {
				return f.err
			}
			return io.ErrUnexpectedEOF
		}
		entry := f.codeTab[f.bits&flateDecCodeMask]
		cl := uint(entry & flateDecLenMask)
		if cl == 0 || cl > f.nbits {
			if cl > f.nbits && f.nbits < flateDecCodeBits {
				if f.err != nil {
					return f.err
				}
				return io.ErrUnexpectedEOF
			}
			return errFlateCorrupt
		}
		f.bits >>= cl
		f.nbits -= cl
		sym := int(entry >> 16)
		switch {
		case sym < 16:
			f.lengths[i] = uint8(sym)
			i++
		case sym == 16:
			if i == 0 {
				return errFlateCorrupt
			}
			rep, ok := f.readBits(2)
			if !ok {
				if f.err != nil {
					return f.err
				}
				return io.ErrUnexpectedEOF
			}
			cnt := int(rep) + 3
			if i+cnt > total {
				return errFlateCorrupt
			}
			prev := f.lengths[i-1]
			for range cnt {
				f.lengths[i] = prev
				i++
			}
		case sym == 17:
			rep, ok := f.readBits(3)
			if !ok {
				if f.err != nil {
					return f.err
				}
				return io.ErrUnexpectedEOF
			}
			cnt := int(rep) + 3
			if i+cnt > total {
				return errFlateCorrupt
			}
			clear(f.lengths[i : i+cnt])
			i += cnt
		default:
			rep, ok := f.readBits(7)
			if !ok {
				if f.err != nil {
					return f.err
				}
				return io.ErrUnexpectedEOF
			}
			cnt := int(rep) + 11
			if i+cnt > total {
				return errFlateCorrupt
			}
			clear(f.lengths[i : i+cnt])
			i += cnt
		}
	}
	if err := buildFlateLitTable(f.lengths[:hlit], &f.litTab); err != nil {
		return err
	}
	return buildFlateDistTable(f.lengths[hlit:total], &f.distTab)
}

// decodeHuffStream 在流式输出窗口中执行汇编或无分支64-bit高速Huffman解码与LZ77拷贝，直至窗口满、块结束或出错
func (f *FlateReader) decodeHuffStream() {
	litTab := &f.litTab
	distTab := &f.distTab
	if f.useFixed {
		litTab = &flateFixedLitTab
		distTab = &flateFixedDistTab
	}
	in := f.in[:]
	out := f.out[:]
	inPos := f.inPos
	inEnd := f.inEnd
	bb := f.bits
	nb := f.nbits
	w := f.outWrite
	hist := f.histTotal
	const outFastLimit = flateDecOutBufSize - 280
	for {
		if inEnd-inPos >= 16 && w < outFastLimit {
			st := flateDecodeFastState{
				in:      &in[0],
				inPos:   inPos,
				inLim:   inEnd - 16,
				out:     &out[0],
				outPos:  w,
				outLim:  outFastLimit,
				outMin:  0,
				hist:    hist,
				bits:    bb,
				nbits:   uint64(nb),
				litTab:  &litTab[0],
				distTab: &distTab[0],
			}
			if simdFlateDecodeHuffFast(&st) {
				inPos = st.inPos
				w = st.outPos
				hist = st.hist
				bb = st.bits
				nb = uint(st.nbits)
				if st.status == 1 {
					f.inPos, f.bits, f.nbits, f.outWrite, f.histTotal = inPos, bb, nb, w, hist
					if f.finalBlk {
						f.step = flateDecStepDone
						f.err = io.EOF
					} else {
						f.step = flateDecStepBlock
					}
					return
				}
				if st.status == 2 {
					f.err = errFlateCorrupt
					return
				}
			} else {
				for inEnd-inPos >= 16 && w < outFastLimit {
					if nb < 56 {
						pad := (nb + 8) &^ 7
						bb |= (binary.LittleEndian.Uint64(in[inPos:]) << pad) >> (pad - nb)
						inPos += int((63 - nb) >> 3)
						nb |= 56
					}
					e := litTab[bb&flateDecLitMask]
					if int32(e) < 0 {
						cl := uint(e & flateDecLenMask)
						bb >>= cl
						nb -= cl
						out[w] = byte(e >> 16)
						w++
						hist++
						e = litTab[bb&flateDecLitMask]
						if int32(e) < 0 {
							cl = uint(e & flateDecLenMask)
							bb >>= cl
							nb -= cl
							out[w] = byte(e >> 16)
							w++
							hist++
							e = litTab[bb&flateDecLitMask]
							if int32(e) < 0 {
								cl = uint(e & flateDecLenMask)
								bb >>= cl
								nb -= cl
								out[w] = byte(e >> 16)
								w++
								hist++
								e = litTab[bb&flateDecLitMask]
								if int32(e) < 0 {
									cl = uint(e & flateDecLenMask)
									bb >>= cl
									nb -= cl
									out[w] = byte(e >> 16)
									w++
									hist++
									continue
								}
							}
						}
					}
					kind := (e >> flateDecKindShift) & flateDecKindMask
					if kind == flateDecKindSub {
						bb >>= flateDecLitBits
						nb -= flateDecLitBits
						sb := (e >> flateDecExtraShift) & flateDecExtraMask
						e = litTab[int(e>>16)+int(bb&((uint64(1)<<sb)-1))]
						kind = (e >> flateDecKindShift) & flateDecKindMask
					}
					switch kind {
					case flateDecKindLit:
						cl := uint(e & flateDecLenMask)
						bb >>= cl
						nb -= cl
						out[w] = byte(e >> 16)
						w++
						hist++
					case flateDecKindEOB:
						cl := uint(e & flateDecLenMask)
						bb >>= cl
						nb -= cl
						f.inPos, f.bits, f.nbits, f.outWrite, f.histTotal = inPos, bb, nb, w, hist
						if f.finalBlk {
							f.step = flateDecStepDone
							f.err = io.EOF
						} else {
							f.step = flateDecStepBlock
						}
						return
					case flateDecKindLen:
						cl := uint(e & flateDecLenMask)
						ex := uint((e >> flateDecExtraShift) & flateDecExtraMask)
						bb >>= cl
						nb -= cl
						matchLen := int(e>>16) + int(bb&((uint64(1)<<ex)-1))
						bb >>= ex
						nb -= ex
						if nb < 28 {
							pad := (nb + 8) &^ 7
							bb |= (binary.LittleEndian.Uint64(in[inPos:]) << pad) >> (pad - nb)
							inPos += int((63 - nb) >> 3)
							nb |= 56
						}
						de := distTab[bb&flateDecDistMask]
						dkind := (de >> flateDecKindShift) & flateDecKindMask
						if dkind == flateDecKindSub {
							bb >>= flateDecDistBits
							nb -= flateDecDistBits
							sb := (de >> flateDecExtraShift) & flateDecExtraMask
							de = distTab[int(de>>16)+int(bb&((uint64(1)<<sb)-1))]
							dkind = (de >> flateDecKindShift) & flateDecKindMask
						}
						if dkind != flateDecKindDist {
							f.err = errFlateCorrupt
							return
						}
						dcl := uint(de & flateDecLenMask)
						dex := uint((de >> flateDecExtraShift) & flateDecExtraMask)
						bb >>= dcl
						nb -= dcl
						dist := int(de>>16) + int(bb&((uint64(1)<<dex)-1))
						bb >>= dex
						nb -= dex
						if uint64(dist) > hist || dist > w {
							f.err = errFlateCorrupt
							return
						}
						copyFlateMatchFast(out, w, dist, matchLen)
						w += matchLen
						hist += uint64(matchLen)
					default:
						f.err = errFlateCorrupt
						return
					}
				}
			}
		}
		f.inPos, f.bits, f.nbits, f.outWrite, f.histTotal = inPos, bb, nb, w, hist
		if w >= outFastLimit {
			return
		}
		if inEnd-inPos < 16 && !f.srcEOF {
			f.fillInput(16)
			inPos, inEnd = f.inPos, f.inEnd
			if inEnd-inPos >= 16 {
				continue
			}
		}
		if nb < 15 {
			f.refillBits(15)
			inPos, inEnd, bb, nb = f.inPos, f.inEnd, f.bits, f.nbits
		}
		if nb == 0 {
			if f.err == nil {
				f.err = io.ErrUnexpectedEOF
			}
			return
		}
		e := litTab[bb&flateDecLitMask]
		kind := (e >> flateDecKindShift) & flateDecKindMask
		if kind == flateDecKindSub {
			if nb <= flateDecLitBits {
				if f.err == nil {
					f.err = io.ErrUnexpectedEOF
				}
				return
			}
			bb >>= flateDecLitBits
			nb -= flateDecLitBits
			sb := (e >> flateDecExtraShift) & flateDecExtraMask
			e = litTab[int(e>>16)+int(bb&((uint64(1)<<sb)-1))]
			kind = (e >> flateDecKindShift) & flateDecKindMask
		}
		cl := uint(e & flateDecLenMask)
		if kind == flateDecKindInv || cl == 0 || cl > nb {
			if cl > nb && f.srcEOF {
				if f.err == nil {
					f.err = io.ErrUnexpectedEOF
				}
				return
			}
			f.err = errFlateCorrupt
			return
		}
		bb >>= cl
		nb -= cl
		switch kind {
		case flateDecKindLit:
			out[w] = byte(e >> 16)
			w++
			hist++
		case flateDecKindEOB:
			f.inPos, f.bits, f.nbits, f.outWrite, f.histTotal = inPos, bb, nb, w, hist
			if f.finalBlk {
				f.step = flateDecStepDone
				f.err = io.EOF
			} else {
				f.step = flateDecStepBlock
			}
			return
		case flateDecKindLen:
			ex := uint((e >> flateDecExtraShift) & flateDecExtraMask)
			if nb < ex {
				f.inPos, f.bits, f.nbits = inPos, bb, nb
				if !f.refillBits(ex) {
					if f.err == nil {
						f.err = io.ErrUnexpectedEOF
					}
					return
				}
				inPos, inEnd, bb, nb = f.inPos, f.inEnd, f.bits, f.nbits
			}
			matchLen := int(e>>16) + int(bb&((uint64(1)<<ex)-1))
			bb >>= ex
			nb -= ex
			if nb < 15 {
				f.inPos, f.bits, f.nbits = inPos, bb, nb
				f.refillBits(15)
				inPos, inEnd, bb, nb = f.inPos, f.inEnd, f.bits, f.nbits
			}
			if nb == 0 {
				if f.err == nil {
					f.err = io.ErrUnexpectedEOF
				}
				return
			}
			de := distTab[bb&flateDecDistMask]
			dkind := (de >> flateDecKindShift) & flateDecKindMask
			if dkind == flateDecKindSub {
				if nb <= flateDecDistBits {
					if f.err == nil {
						f.err = io.ErrUnexpectedEOF
					}
					return
				}
				bb >>= flateDecDistBits
				nb -= flateDecDistBits
				sb := (de >> flateDecExtraShift) & flateDecExtraMask
				de = distTab[int(de>>16)+int(bb&((uint64(1)<<sb)-1))]
				dkind = (de >> flateDecKindShift) & flateDecKindMask
			}
			dcl := uint(de & flateDecLenMask)
			if dkind != flateDecKindDist || dcl == 0 || dcl > nb {
				if dcl > nb && f.srcEOF {
					if f.err == nil {
						f.err = io.ErrUnexpectedEOF
					}
					return
				}
				f.err = errFlateCorrupt
				return
			}
			bb >>= dcl
			nb -= dcl
			dex := uint((de >> flateDecExtraShift) & flateDecExtraMask)
			if nb < dex {
				f.inPos, f.bits, f.nbits = inPos, bb, nb
				if !f.refillBits(dex) {
					if f.err == nil {
						f.err = io.ErrUnexpectedEOF
					}
					return
				}
				inPos, inEnd, bb, nb = f.inPos, f.inEnd, f.bits, f.nbits
			}
			dist := int(de>>16) + int(bb&((uint64(1)<<dex)-1))
			bb >>= dex
			nb -= dex
			if uint64(dist) > hist || dist > w {
				f.err = errFlateCorrupt
				return
			}
			copyFlateMatchSafe(out, w, dist, matchLen)
			w += matchLen
			hist += uint64(matchLen)
		default:
			f.err = errFlateCorrupt
			return
		}
	}
}

// decompressSliceLimit 零中间窗口直通解压内存DEFLATE切片并追加至dst，支持可选最大追加字节上限，返回新切片与已消费源字节数
// 入参: dst 目标前缀切片, src 原始DEFLATE压缩字节, maxOut 本次允许追加的最大字节数(<=0表示不限制)
// 返回: []byte 解压结果切片, int 已消费的src字节数, error 超限返回ErrLimit，其余返回格式或截断错误
func (f *FlateReader) decompressSliceLimit(dst, src []byte, maxOut int64) ([]byte, int, error) {
	base := len(dst)
	hasLimit := maxOut > 0
	var maxEnd int
	if hasLimit {
		if base <= math.MaxInt-320 && maxOut <= int64(math.MaxInt-320-base) {
			maxEnd = base + int(maxOut)
		} else {
			hasLimit = false
		}
	}
	if cap(dst)-base < len(src)*2 {
		grow := max(len(src)*3, 4096)
		if hasLimit {
			capBound := maxEnd - base + 320
			if capBound < grow {
				grow = capBound
			}
		}
		if grow > cap(dst)-base {
			nb := make([]byte, base, base+grow)
			copy(nb, dst)
			dst = nb
		}
	}
	inPos := 0
	inEnd := len(src)
	var bb uint64
	var nb uint
	refill := func(need uint) bool {
		for nb < need {
			if inEnd-inPos >= 4 && nb <= 32 {
				bb |= uint64(binary.LittleEndian.Uint32(src[inPos:])) << nb
				inPos += 4
				nb += 32
				continue
			}
			if inPos >= inEnd {
				return nb >= need
			}
			bb |= uint64(src[inPos]) << nb
			inPos++
			nb += 8
		}
		return true
	}
	ensureOut := func(extra int) {
		if cap(dst)-len(dst) >= extra {
			return
		}
		newCap := max(cap(dst)*2, len(dst)+extra+4096)
		if hasLimit {
			limCap := maxEnd + 320
			if newCap > limCap {
				newCap = max(limCap, len(dst)+extra)
			}
		}
		grown := make([]byte, len(dst), newCap)
		copy(grown, dst)
		dst = grown
	}
	for {
		if nb < 3 && !refill(3) {
			return dst, inPos, io.ErrUnexpectedEOF
		}
		hdr := uint32(bb & 7)
		bb >>= 3
		nb -= 3
		finalBlk := (hdr & 1) != 0
		switch hdr >> 1 {
		case 0:
			drop := nb & 7
			bb >>= drop
			nb -= drop
			back := int(nb >> 3)
			inPos -= back
			bb = 0
			nb = 0
			if inEnd-inPos < 4 {
				return dst, inPos, io.ErrUnexpectedEOF
			}
			blen := int(binary.LittleEndian.Uint16(src[inPos : inPos+2]))
			nlen := int(binary.LittleEndian.Uint16(src[inPos+2 : inPos+4]))
			inPos += 4
			if uint16(blen) != ^uint16(nlen) {
				return dst, inPos, errFlateCorrupt
			}
			if hasLimit && blen > maxEnd-len(dst) {
				return dst, inPos, ErrLimit
			}
			if inEnd-inPos < blen {
				return dst, inPos, io.ErrUnexpectedEOF
			}
			ensureOut(blen + 16)
			w := len(dst)
			copy(dst[w:w+blen], src[inPos:inPos+blen])
			dst = dst[:w+blen]
			inPos += blen
		case 1, 2:
			litTab := &flateFixedLitTab
			distTab := &flateFixedDistTab
			if hdr>>1 == 2 {
				if nb < 14 && !refill(14) {
					return dst, inPos, io.ErrUnexpectedEOF
				}
				hlit := int(bb&0x1F) + 257
				hdist := int((bb>>5)&0x1F) + 1
				hclen := int((bb>>10)&0x0F) + 4
				bb >>= 14
				nb -= 14
				if hlit > 286 || hdist > 30 {
					return dst, inPos, errFlateCorrupt
				}
				var codeLens [19]uint8
				for i := range hclen {
					if nb < 3 && !refill(3) {
						return dst, inPos, io.ErrUnexpectedEOF
					}
					codeLens[flateDecCodeOrder[i]] = uint8(bb & 7)
					bb >>= 3
					nb -= 3
				}
				if err := buildFlateCodeTable(codeLens[:], &f.codeTab); err != nil {
					return dst, inPos, err
				}
				total := hlit + hdist
				for i := 0; i < total; {
					if nb < flateDecCodeBits {
						_ = refill(flateDecCodeBits)
					}
					if nb == 0 {
						return dst, inPos, io.ErrUnexpectedEOF
					}
					ce := f.codeTab[bb&flateDecCodeMask]
					cl := uint(ce & flateDecLenMask)
					if cl == 0 || cl > nb {
						if cl > nb {
							return dst, inPos, io.ErrUnexpectedEOF
						}
						return dst, inPos, errFlateCorrupt
					}
					bb >>= cl
					nb -= cl
					sym := int(ce >> 16)
					switch {
					case sym < 16:
						f.lengths[i] = uint8(sym)
						i++
					case sym == 16:
						if i == 0 {
							return dst, inPos, errFlateCorrupt
						}
						if nb < 2 && !refill(2) {
							return dst, inPos, io.ErrUnexpectedEOF
						}
						cnt := int(bb&3) + 3
						bb >>= 2
						nb -= 2
						if i+cnt > total {
							return dst, inPos, errFlateCorrupt
						}
						prev := f.lengths[i-1]
						for range cnt {
							f.lengths[i] = prev
							i++
						}
					case sym == 17:
						if nb < 3 && !refill(3) {
							return dst, inPos, io.ErrUnexpectedEOF
						}
						cnt := int(bb&7) + 3
						bb >>= 3
						nb -= 3
						if i+cnt > total {
							return dst, inPos, errFlateCorrupt
						}
						clear(f.lengths[i : i+cnt])
						i += cnt
					default:
						if nb < 7 && !refill(7) {
							return dst, inPos, io.ErrUnexpectedEOF
						}
						cnt := int(bb&0x7F) + 11
						bb >>= 7
						nb -= 7
						if i+cnt > total {
							return dst, inPos, errFlateCorrupt
						}
						clear(f.lengths[i : i+cnt])
						i += cnt
					}
				}
				if err := buildFlateLitTable(f.lengths[:hlit], &f.litTab); err != nil {
					return dst, inPos, err
				}
				if err := buildFlateDistTable(f.lengths[hlit:total], &f.distTab); err != nil {
					return dst, inPos, err
				}
				litTab = &f.litTab
				distTab = &f.distTab
			}
			for {
				if !hasLimit || maxEnd-len(dst) > 280 {
					ensureOut(512)
				}
				buf := dst[:cap(dst)]
				w := len(dst)
				outLim := cap(dst) - 280
				if hasLimit {
					limFast := maxEnd - 280
					if limFast < outLim {
						outLim = limFast
					}
				}
				blockDone := false
				if inEnd-inPos >= 16 && w < outLim {
					st := flateDecodeFastState{
						in:      &src[0],
						inPos:   inPos,
						inLim:   inEnd - 16,
						out:     &buf[0],
						outPos:  w,
						outLim:  outLim,
						outMin:  base,
						hist:    uint64(w - base),
						bits:    bb,
						nbits:   uint64(nb),
						litTab:  &litTab[0],
						distTab: &distTab[0],
					}
					if simdFlateDecodeHuffFast(&st) {
						inPos = st.inPos
						w = st.outPos
						bb = st.bits
						nb = uint(st.nbits)
						if st.status == 1 {
							blockDone = true
						} else if st.status == 2 {
							return buf[:w], inPos, errFlateCorrupt
						}
					} else {
						for inEnd-inPos >= 16 && w < outLim {
							if nb < 56 {
								pad := (nb + 8) &^ 7
								bb |= (binary.LittleEndian.Uint64(src[inPos:]) << pad) >> (pad - nb)
								inPos += int((63 - nb) >> 3)
								nb |= 56
							}
							e := litTab[bb&flateDecLitMask]
							if int32(e) < 0 {
								cl := uint(e & flateDecLenMask)
								bb >>= cl
								nb -= cl
								buf[w] = byte(e >> 16)
								w++
								e = litTab[bb&flateDecLitMask]
								if int32(e) < 0 {
									cl = uint(e & flateDecLenMask)
									bb >>= cl
									nb -= cl
									buf[w] = byte(e >> 16)
									w++
									e = litTab[bb&flateDecLitMask]
									if int32(e) < 0 {
										cl = uint(e & flateDecLenMask)
										bb >>= cl
										nb -= cl
										buf[w] = byte(e >> 16)
										w++
										e = litTab[bb&flateDecLitMask]
										if int32(e) < 0 {
											cl = uint(e & flateDecLenMask)
											bb >>= cl
											nb -= cl
											buf[w] = byte(e >> 16)
											w++
											continue
										}
									}
								}
							}
							kind := (e >> flateDecKindShift) & flateDecKindMask
							if kind == flateDecKindSub {
								bb >>= flateDecLitBits
								nb -= flateDecLitBits
								sb := (e >> flateDecExtraShift) & flateDecExtraMask
								e = litTab[int(e>>16)+int(bb&((uint64(1)<<sb)-1))]
								kind = (e >> flateDecKindShift) & flateDecKindMask
							}
							switch kind {
							case flateDecKindLit:
								cl := uint(e & flateDecLenMask)
								bb >>= cl
								nb -= cl
								buf[w] = byte(e >> 16)
								w++
							case flateDecKindEOB:
								cl := uint(e & flateDecLenMask)
								bb >>= cl
								nb -= cl
								blockDone = true
							case flateDecKindLen:
								cl := uint(e & flateDecLenMask)
								ex := uint((e >> flateDecExtraShift) & flateDecExtraMask)
								bb >>= cl
								nb -= cl
								matchLen := int(e>>16) + int(bb&((uint64(1)<<ex)-1))
								bb >>= ex
								nb -= ex
								if nb < 28 {
									pad := (nb + 8) &^ 7
									bb |= (binary.LittleEndian.Uint64(src[inPos:]) << pad) >> (pad - nb)
									inPos += int((63 - nb) >> 3)
									nb |= 56
								}
								de := distTab[bb&flateDecDistMask]
								dkind := (de >> flateDecKindShift) & flateDecKindMask
								if dkind == flateDecKindSub {
									bb >>= flateDecDistBits
									nb -= flateDecDistBits
									sb := (de >> flateDecExtraShift) & flateDecExtraMask
									de = distTab[int(de>>16)+int(bb&((uint64(1)<<sb)-1))]
									dkind = (de >> flateDecKindShift) & flateDecKindMask
								}
								if dkind != flateDecKindDist {
									return buf[:w], inPos, errFlateCorrupt
								}
								dcl := uint(de & flateDecLenMask)
								dex := uint((de >> flateDecExtraShift) & flateDecExtraMask)
								bb >>= dcl
								nb -= dcl
								dist := int(de>>16) + int(bb&((uint64(1)<<dex)-1))
								bb >>= dex
								nb -= dex
								if dist > w-base {
									return buf[:w], inPos, errFlateCorrupt
								}
								copyFlateMatchFast(buf, w, dist, matchLen)
								w += matchLen
							default:
								return buf[:w], inPos, errFlateCorrupt
							}
							if blockDone {
								break
							}
						}
					}
				}
				dst = buf[:w]
				if blockDone {
					break
				}
				if w >= cap(dst)-280 && (!hasLimit || maxEnd-w > 280) {
					continue
				}
				if nb < 15 {
					_ = refill(15)
				}
				if nb == 0 {
					return dst, inPos, io.ErrUnexpectedEOF
				}
				e := litTab[bb&flateDecLitMask]
				kind := (e >> flateDecKindShift) & flateDecKindMask
				if kind == flateDecKindSub {
					if nb <= flateDecLitBits {
						return dst, inPos, io.ErrUnexpectedEOF
					}
					bb >>= flateDecLitBits
					nb -= flateDecLitBits
					sb := (e >> flateDecExtraShift) & flateDecExtraMask
					e = litTab[int(e>>16)+int(bb&((uint64(1)<<sb)-1))]
					kind = (e >> flateDecKindShift) & flateDecKindMask
				}
				cl := uint(e & flateDecLenMask)
				if kind == flateDecKindInv || cl == 0 || cl > nb {
					if cl > nb {
						return dst, inPos, io.ErrUnexpectedEOF
					}
					return dst, inPos, errFlateCorrupt
				}
				bb >>= cl
				nb -= cl
				switch kind {
				case flateDecKindLit:
					if hasLimit && len(dst) >= maxEnd {
						return dst, inPos, ErrLimit
					}
					dst = append(dst, byte(e>>16))
				case flateDecKindEOB:
					blockDone = true
				case flateDecKindLen:
					ex := uint((e >> flateDecExtraShift) & flateDecExtraMask)
					if nb < ex && !refill(ex) {
						return dst, inPos, io.ErrUnexpectedEOF
					}
					matchLen := int(e>>16) + int(bb&((uint64(1)<<ex)-1))
					bb >>= ex
					nb -= ex
					if nb < 15 {
						_ = refill(15)
					}
					if nb == 0 {
						return dst, inPos, io.ErrUnexpectedEOF
					}
					de := distTab[bb&flateDecDistMask]
					dkind := (de >> flateDecKindShift) & flateDecKindMask
					if dkind == flateDecKindSub {
						if nb <= flateDecDistBits {
							return dst, inPos, io.ErrUnexpectedEOF
						}
						bb >>= flateDecDistBits
						nb -= flateDecDistBits
						sb := (de >> flateDecExtraShift) & flateDecExtraMask
						de = distTab[int(de>>16)+int(bb&((uint64(1)<<sb)-1))]
						dkind = (de >> flateDecKindShift) & flateDecKindMask
					}
					dcl := uint(de & flateDecLenMask)
					if dkind != flateDecKindDist || dcl == 0 || dcl > nb {
						if dcl > nb {
							return dst, inPos, io.ErrUnexpectedEOF
						}
						return dst, inPos, errFlateCorrupt
					}
					bb >>= dcl
					nb -= dcl
					dex := uint((de >> flateDecExtraShift) & flateDecExtraMask)
					if nb < dex && !refill(dex) {
						return dst, inPos, io.ErrUnexpectedEOF
					}
					dist := int(de>>16) + int(bb&((uint64(1)<<dex)-1))
					bb >>= dex
					nb -= dex
					if dist > len(dst)-base {
						return dst, inPos, errFlateCorrupt
					}
					if hasLimit && matchLen > maxEnd-len(dst) {
						return dst, inPos, ErrLimit
					}
					ensureOut(matchLen + 16)
					w2 := len(dst)
					copyFlateMatchSafe(dst[:w2+matchLen], w2, dist, matchLen)
					dst = dst[:w2+matchLen]
				default:
					return dst, inPos, errFlateCorrupt
				}
				if blockDone {
					break
				}
			}
		default:
			return dst, inPos, errFlateCorrupt
		}
		if finalBlk {
			drop := nb & 7
			bb >>= drop
			nb -= drop
			consumed := inPos - int(nb>>3)
			return dst, consumed, nil
		}
	}
}
