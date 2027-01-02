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
	"io"
	"sync"
)

// 标准DEFLATE与Zlib压缩级别常量
const (
	FlateNoCompression      = 0
	FlateBestSpeed          = 1
	FlateBestCompression    = 9
	FlateDefaultCompression = -1
)

// zlibWriterPool 复用ZlibWriter外壳结构体
var zlibWriterPool sync.Pool

// sliceAppendWriter 将io.Writer写入零拷贝追加到目标字节切片
type sliceAppendWriter struct {
	buf []byte
}

// FlateWriter 实现严格遵循RFC 1951的零依赖高速无损DEFLATE流式压缩器，采用16-bit窗口内偏移紧凑哈希、PNG行步距零哈希预探测与无分支64-bit位流刷写
type FlateWriter struct {
	level          int
	bw             pngFlateBitWriter
	win            [pngFlateWinBufSize]byte
	pos            int
	filled         int
	blockStart     int
	pendingLit     int
	minCand        int
	rowStride      int
	lastDist       int
	hashUsed       int
	hashStaleShift int
	winBase        uint32
	miss           uint32
	head3          *[pngFlateHash3Size]uint16
	prev           *[pngFlateWindowSize]uint16
	seqs           []pngFlateLZSeq
	lits           []byte
	head           [pngFlateBucketSlots]uint16
	litFreq        [286]uint32
	distFreq       [30]uint32
	head3Used      bool
	canStore       bool
	usedStored     bool
	closed         bool
	huff           pngFlateHuffScratch
}

// ZlibWriter 实现严格遵循RFC 1950的高速无损zlib流式压缩器，内置SIMD加速Adler-32校验与FlateWriter核心
type ZlibWriter struct {
	dst         io.Writer
	fw          *FlateWriter
	level       int
	adler       uint32
	meta        [4]byte
	wroteHeader bool
	closed      bool
	err         error
}

// NewFlateWriter 创建严格遵循RFC 1951的高速DEFLATE流式压缩器
// 入参: w 目标输出流, level 压缩级别(-1默认, 0无压缩, 1..9压缩级别)
// 返回: *FlateWriter 压缩器实例, error 参数错误
func NewFlateWriter(w io.Writer, level int) (*FlateWriter, error) {
	if w == nil || level < -1 || level > 9 {
		return nil, ErrInvalid
	}
	return newPNGFlateWriter(w, level), nil
}

// AcquireFlateWriter 从有界常驻热槽或溢流复用池借出并初始化高速DEFLATE流式压缩器
// 入参: w 目标输出流, level 压缩级别(-1默认, 0..9)
// 返回: *FlateWriter 压缩器实例
func AcquireFlateWriter(w io.Writer, level int) *FlateWriter {
	if w == nil {
		w = io.Discard
	}
	if fw := flateGlobalWriterPool.get(); fw != nil {
		fw.setLevel(level)
		fw.reset(w)
		return fw
	}
	return newPNGFlateWriter(w, level)
}

// ReleaseFlateWriter 解绑输出流、释放一次性超大峰值切片交GC并归还FlateWriter至有界常驻热槽或溢流复用池
// 入参: fw 压缩器实例
func ReleaseFlateWriter(fw *FlateWriter) {
	if fw == nil {
		return
	}
	if cap(fw.seqs) > pngFlateMaxSeqs*4 {
		fw.seqs = nil
	} else {
		fw.seqs = fw.seqs[:0]
	}
	if cap(fw.lits) > 256<<10 {
		fw.lits = nil
	} else {
		fw.lits = fw.lits[:0]
	}
	if fw.level < 6 && fw.prev != nil {
		fw.prev = nil
	}
	fw.bw.reset(io.Discard)
	fw.clearHashes()
	fw.pos = 0
	fw.filled = 0
	fw.blockStart = 0
	fw.pendingLit = 0
	fw.minCand = 0
	fw.rowStride = 0
	fw.lastDist = 0
	fw.winBase = 0
	fw.miss = 0
	fw.canStore = true
	fw.usedStored = false
	fw.closed = false
	flateGlobalWriterPool.put(fw)
}

// NewZlibWriter 创建严格遵循RFC 1950的高速zlib流式压缩器
// 入参: w 目标输出流, level 压缩级别(-1默认, 0无压缩, 1..9压缩级别)
// 返回: *ZlibWriter 压缩器实例, error 参数错误
func NewZlibWriter(w io.Writer, level int) (*ZlibWriter, error) {
	if w == nil || level < -1 || level > 9 {
		return nil, ErrInvalid
	}
	lvl := pngFlateClampLevel(level)
	return &ZlibWriter{
		dst:   w,
		fw:    newPNGFlateWriter(w, lvl),
		level: lvl,
		adler: 1,
	}, nil
}

// AcquireZlibWriter 从复用池借出并初始化高速zlib流式压缩器
// 入参: w 目标输出流, level 压缩级别(-1默认, 0..9)
// 返回: *ZlibWriter 压缩器实例
func AcquireZlibWriter(w io.Writer, level int) *ZlibWriter {
	if w == nil {
		w = io.Discard
	}
	lvl := pngFlateClampLevel(level)
	var zw *ZlibWriter
	if v := zlibWriterPool.Get(); v != nil {
		zw = v.(*ZlibWriter)
		zw.dst = w
		zw.level = lvl
		zw.adler = 1
		zw.wroteHeader = false
		zw.closed = false
		zw.err = nil
		if zw.fw == nil {
			zw.fw = AcquireFlateWriter(w, lvl)
		} else {
			zw.fw.setLevel(lvl)
			zw.fw.reset(w)
		}
		return zw
	}
	return &ZlibWriter{
		dst:   w,
		fw:    AcquireFlateWriter(w, lvl),
		level: lvl,
		adler: 1,
	}
}

// ReleaseZlibWriter 解绑输出流并归还ZlibWriter及其内部FlateWriter至复用池
// 入参: zw 压缩器实例
func ReleaseZlibWriter(zw *ZlibWriter) {
	if zw == nil {
		return
	}
	if zw.fw != nil {
		ReleaseFlateWriter(zw.fw)
		zw.fw = nil
	}
	zw.dst = nil
	zw.err = nil
	zlibWriterPool.Put(zw)
}

// CompressFlateAppend 将src以标准RFC 1951 DEFLATE无损压缩并追加至dst返回
// 入参: dst 目标前缀切片（可为nil）, src 待压缩源数据, level 压缩级别(-1默认, 0..9)
// 返回: []byte 追加压缩结果后的切片, error 压缩或参数错误
func CompressFlateAppend(dst, src []byte, level int) ([]byte, error) {
	if level < -1 || level > 9 {
		return dst, ErrInvalid
	}
	fw := AcquireFlateWriter(io.Discard, level)
	out := fw.CompressAppend(dst, src)
	ReleaseFlateWriter(fw)
	return out, nil
}

// CompressZlibAppend 将src以标准RFC 1950 zlib无损压缩（内置SIMD Adler-32）并追加至dst返回
// 入参: dst 目标前缀切片（可为nil）, src 待压缩源数据, level 压缩级别(-1默认, 0..9)
// 返回: []byte 追加压缩结果后的切片, error 压缩或参数错误
func CompressZlibAppend(dst, src []byte, level int) ([]byte, error) {
	if level < -1 || level > 9 {
		return dst, ErrInvalid
	}
	lvl := pngFlateClampLevel(level)
	hdr := pngZlibHeader(lvl)
	dst = append(dst, hdr[0], hdr[1])
	fw := AcquireFlateWriter(io.Discard, lvl)
	out := fw.CompressAppend(dst, src)
	ReleaseFlateWriter(fw)
	adler := simdAdler32Update(1, src)
	return binary.BigEndian.AppendUint32(out, adler), nil
}

// Write 压缩写入字节流至底层输出流
// 入参: p 待压缩字节切片
// 返回: int 已写入字节数, error 写入错误
func (w *FlateWriter) Write(p []byte) (int, error) {
	if w == nil || w.closed {
		return 0, ErrInvalid
	}
	return w.write(p)
}

// Flush 压缩完当前前瞻缓冲并输出RFC 1951字节对齐同步块(Z_SYNC_FLUSH)
// 返回: error 写入错误
func (w *FlateWriter) Flush() error {
	if w == nil || w.closed {
		return ErrInvalid
	}
	return w.flush()
}

// Close 压缩完残留数据并写出RFC 1951终结块(BFINAL=1)
// 返回: error 写入错误
func (w *FlateWriter) Close() error {
	if w == nil {
		return nil
	}
	return w.close()
}

// Reset 重置FlateWriter以复用内部缓冲与哈希表并绑定新输出流
// 入参: dst 新目标输出流
func (w *FlateWriter) Reset(dst io.Writer) {
	if w == nil {
		return
	}
	if dst == nil {
		dst = io.Discard
	}
	w.reset(dst)
}

// ResetLevel 重置FlateWriter并切换压缩级别以供独占Worker反复复用
// 入参: dst 新目标输出流, level 压缩级别(-1默认, 0..9)
// 返回: error 参数错误
func (w *FlateWriter) ResetLevel(dst io.Writer, level int) error {
	if w == nil || level < -1 || level > 9 {
		return ErrInvalid
	}
	if dst == nil {
		dst = io.Discard
	}
	w.setLevel(level)
	w.reset(dst)
	return nil
}

// ResetWithPreset 重置FlateWriter并使用最多32KB预设字典预热滑动窗口与哈希链（不输出任何比特）
// 入参: dst 新目标输出流, dict 预设历史字典字节
func (w *FlateWriter) ResetWithPreset(dst io.Writer, dict []byte) {
	if w == nil {
		return
	}
	w.Reset(dst)
	w.presetWindow(dict)
}

// CompressAppend 使用当前独占FlateWriter将src无损压缩为RFC 1951 DEFLATE并追加至dst返回
// 入参: dst 目标前缀切片（可为nil）, src 待压缩源数据
// 返回: []byte 追加压缩结果后的切片
func (w *FlateWriter) CompressAppend(dst, src []byte) []byte {
	if w == nil {
		return dst
	}
	aw := sliceAppendWriter{buf: dst}
	w.reset(&aw)
	_, _ = w.write(src)
	_ = w.close()
	w.bw.dst = io.Discard
	return aw.buf
}

// Write 压缩写入字节流并通过SIMD增量更新Adler-32校验和
// 入参: p 待压缩字节切片
// 返回: int 已写入字节数, error 写入错误
func (w *ZlibWriter) Write(p []byte) (int, error) {
	if w == nil || w.closed {
		return 0, ErrInvalid
	}
	if w.err != nil {
		return 0, w.err
	}
	if err := w.ensureHeader(); err != nil {
		return 0, err
	}
	if len(p) == 0 {
		return 0, nil
	}
	w.adler = simdAdler32Update(w.adler, p)
	n, err := w.fw.write(p)
	if err != nil {
		w.err = err
	}
	return n, err
}

// Flush 输出RFC 1951字节对齐同步块以立即向底层流可见
// 返回: error 写入错误
func (w *ZlibWriter) Flush() error {
	if w == nil || w.closed {
		return ErrInvalid
	}
	if w.err != nil {
		return w.err
	}
	if err := w.ensureHeader(); err != nil {
		return err
	}
	if err := w.fw.flush(); err != nil {
		w.err = err
		return err
	}
	return nil
}

// Close 写出DEFLATE终结块与4字节大端Adler-32校验尾
// 返回: error 写入错误
func (w *ZlibWriter) Close() error {
	if w == nil || w.closed {
		if w == nil {
			return nil
		}
		return w.err
	}
	w.closed = true
	if w.err != nil {
		return w.err
	}
	if err := w.ensureHeader(); err != nil {
		return err
	}
	if err := w.fw.close(); err != nil {
		w.err = err
		return err
	}
	binary.BigEndian.PutUint32(w.meta[:4], w.adler)
	if _, err := w.dst.Write(w.meta[:4]); err != nil {
		w.err = err
		return err
	}
	return nil
}

// Reset 重置ZlibWriter至新输出流并复用底层FlateWriter缓冲与哈希表
// 入参: dst 新目标输出流
func (w *ZlibWriter) Reset(dst io.Writer) {
	if w == nil {
		return
	}
	if dst == nil {
		dst = io.Discard
	}
	w.dst = dst
	w.adler = 1
	w.wroteHeader = false
	w.closed = false
	w.err = nil
	if w.fw == nil {
		w.fw = AcquireFlateWriter(dst, w.level)
	} else {
		w.fw.reset(dst)
	}
}

// ResetLevel 重置ZlibWriter并切换压缩级别以供独占Worker反复复用
// 入参: dst 新目标输出流, level 压缩级别(-1默认, 0..9)
// 返回: error 参数错误
func (w *ZlibWriter) ResetLevel(dst io.Writer, level int) error {
	if w == nil || level < -1 || level > 9 {
		return ErrInvalid
	}
	if dst == nil {
		dst = io.Discard
	}
	lvl := pngFlateClampLevel(level)
	w.dst = dst
	w.level = lvl
	w.adler = 1
	w.wroteHeader = false
	w.closed = false
	w.err = nil
	if w.fw == nil {
		w.fw = AcquireFlateWriter(dst, lvl)
	} else {
		w.fw.setLevel(lvl)
		w.fw.reset(dst)
	}
	return nil
}

// CompressAppend 使用当前独占ZlibWriter将src无损压缩为RFC 1950 zlib（内置SIMD Adler-32）并追加至dst返回
// 入参: dst 目标前缀切片（可为nil）, src 待压缩源数据
// 返回: []byte 追加压缩结果后的切片
func (w *ZlibWriter) CompressAppend(dst, src []byte) []byte {
	if w == nil {
		return dst
	}
	w.wroteHeader = false
	w.closed = false
	w.adler = 1
	w.err = nil
	hdr := pngZlibHeader(w.level)
	dst = append(dst, hdr[0], hdr[1])
	if w.fw == nil {
		w.fw = AcquireFlateWriter(io.Discard, w.level)
	}
	dst = w.fw.CompressAppend(dst, src)
	w.closed = true
	adler := simdAdler32Update(1, src)
	return binary.BigEndian.AppendUint32(dst, adler)
}

// ensureHeader 确保在首次输出前写出2字节RFC 1950 zlib头
// 返回: error 写入错误
func (w *ZlibWriter) ensureHeader() error {
	if w.wroteHeader {
		return w.err
	}
	w.wroteHeader = true
	hdr := pngZlibHeader(w.level)
	w.meta[0] = hdr[0]
	w.meta[1] = hdr[1]
	if _, err := w.dst.Write(w.meta[:2]); err != nil {
		w.err = err
		return err
	}
	return nil
}

// Write 将字节切片追加到内部缓冲
// 入参: p 待追加字节切片
// 返回: int 写入字节数, error 恒为nil
func (w *sliceAppendWriter) Write(p []byte) (int, error) {
	w.buf = append(w.buf, p...)
	return len(p), nil
}
