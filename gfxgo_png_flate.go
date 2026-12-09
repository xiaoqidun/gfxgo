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
	"encoding/binary"
	"io"
	"math/bits"
	"sync"
)

// PNG感知DEFLATE位流缓冲、滑动窗口、动态块上限、单/双哈希表与绝对偏移重置阈值常量
const (
	pngFlateBitBufSize       = 8192
	pngFlateWindowSize       = 32768
	pngFlateWindowMask       = pngFlateWindowSize - 1
	pngFlateMaxBlockFast     = 65535
	pngFlateMaxBlockMed      = 131072
	pngFlateMaxBlockDeep     = 262144
	pngFlateWinBufFast       = pngFlateWindowSize + pngFlateMaxBlockFast + 512
	pngFlateWinBufMed        = pngFlateWindowSize + pngFlateMaxBlockMed + 512
	pngFlateWinBufDeep       = pngFlateWindowSize + pngFlateMaxBlockDeep + 512
	pngFlateMaxSeqs          = 88000
	pngFlateHashBits         = 14
	pngFlateHashSize         = 1 << pngFlateHashBits
	pngFlateHashShift        = 32 - pngFlateHashBits
	pngFlateHashMult         = uint32(0x1e35a7bd)
	pngFlateHash3Bits        = 14
	pngFlateHash3Shift       = 32 - pngFlateHash3Bits
	pngFlateHash3Mult        = uint32(0x1e35a7bd)
	pngFlateHash4Bits        = 15
	pngFlateHash4Size        = 1 << pngFlateHash4Bits
	pngFlateHash4Shift       = 32 - pngFlateHash4Bits
	pngFlateHash4Mult        = uint32(0x9e3779b1)
	pngFlateMinMatch         = 3
	pngFlateMaxMatch         = 258
	pngFlateAbsBaseInit      = uint32(65536)
	pngFlateAbsBaseResetFast = uint32(0xD0000)
	pngFlateAbsBaseResetDeep = uint32(0x40000000)
)

// pngFlateBitWriter 使用64位累加器以LSB-first顺序高速写出DEFLATE比特流
type pngFlateBitWriter struct {
	dst   io.Writer
	bits  uint64
	nbits uint
	n     int
	buf   [pngFlateBitBufSize + 256]byte
	err   error
}

// pngFlateLZSeq 描述紧凑零拷贝LZ77序列：从当前原始窗口输出litLen个连续字面量后输出(matchLen,dist)匹配
type pngFlateLZSeq struct {
	litLen   uint32
	matchLen uint16
	dist     uint16
}

// pngFlateSymFreq 保存符号及其出现频次，用于线性Huffman建树排序
type pngFlateSymFreq struct {
	sym  uint16
	freq uint32
}

// pngFlateHuffNode 保存线性Huffman两队列建树过程中的权重与父节点指针
type pngFlateHuffNode struct {
	weight uint64
	parent int16
}

// pngFlateHuffScratch 复用动态Huffman块构建所需的全部工作数组以消除热路径堆分配
type pngFlateHuffScratch struct {
	active    [286]pngFlateSymFreq
	nodes     [286 * 2]pngFlateHuffNode
	depth     [286 * 2]uint16
	litLens   [286]uint8
	litCodes  [286]uint16
	distLens  [30]uint8
	distCodes [30]uint16
	clFreq    [19]uint32
	clLens    [19]uint8
	clCodes   [19]uint16
	rleSym    [286 + 30]uint8
	rleExtra  [286 + 30]uint8
}

// pngFlateWriter 实现严格遵循RFC 1951的高速无损PNG感知DEFLATE流式编码器
type pngFlateWriter struct {
	level       int
	bw          pngFlateBitWriter
	win         []byte
	pos         int
	blockStart  int
	pendingLit  int
	absBase     uint32
	minValidAbs uint32
	table       [pngFlateHashSize]uint32
	table2      []uint32
	table4      []uint32
	prev        []uint32
	seqs        []pngFlateLZSeq
	litFreq     [286]uint32
	distFreq    [30]uint32
	miss        uint32
	huff        pngFlateHuffScratch
}

// RFC 1951字面量、长度、距离、码长树静态查表与编码器复用池
var (
	pngFlateLenBase = [29]uint16{
		3, 4, 5, 6, 7, 8, 9, 10,
		11, 13, 15, 17, 19, 23, 27, 31,
		35, 43, 51, 59, 67, 83, 99, 115,
		131, 163, 195, 227, 258,
	}
	pngFlateLenExtra = [29]uint8{
		0, 0, 0, 0, 0, 0, 0, 0,
		1, 1, 1, 1, 2, 2, 2, 2,
		3, 3, 3, 3, 4, 4, 4, 4,
		5, 5, 5, 5, 0,
	}
	pngFlateDistBase = [30]uint16{
		1, 2, 3, 4, 5, 7, 9, 13,
		17, 25, 33, 49, 65, 97, 129, 193,
		257, 385, 513, 769, 1025, 1537, 2049, 3073,
		4097, 6145, 8193, 12289, 16385, 24577,
	}
	pngFlateDistExtra = [30]uint8{
		0, 0, 0, 0, 1, 1, 2, 2,
		3, 3, 4, 4, 5, 5, 6, 6,
		7, 7, 8, 8, 9, 9, 10, 10,
		11, 11, 12, 12, 13, 13,
	}
	pngFlateCLOrder = [19]uint8{
		16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
	}
	pngFlateLenSymTable   [256]uint8
	pngFlateDistCodeLo    [256]uint8
	pngFlateDistCodeHi    [256]uint8
	pngFlateFixedLitCodes [288]uint16
	pngFlateFixedLitLens  [288]uint8
	pngFlateFixedDistCode [30]uint16
	pngFlateWriterPool    sync.Pool
)

// init 预计算RFC 1951长度码、距离码与固定Huffman编码表
func init() {
	for c := 0; c < 28; c++ {
		start := int(pngFlateLenBase[c]) - 3
		end := int(pngFlateLenBase[c+1]) - 3
		for i := start; i < end; i++ {
			pngFlateLenSymTable[i] = uint8(c)
		}
	}
	pngFlateLenSymTable[255] = 28
	for c := 0; c < 30; c++ {
		start := int(pngFlateDistBase[c]) - 1
		end := 32768
		if c+1 < 30 {
			end = int(pngFlateDistBase[c+1]) - 1
		}
		if start < 256 {
			lim := min(end, 256)
			for d := start; d < lim; d++ {
				pngFlateDistCodeLo[d] = uint8(c)
			}
		} else {
			for d := start; d < end; d += 128 {
				pngFlateDistCodeHi[d>>7] = uint8(c)
			}
		}
	}
	for i := 0; i <= 143; i++ {
		pngFlateFixedLitLens[i] = 8
		pngFlateFixedLitCodes[i] = bits.Reverse16(uint16(48+i)) >> 8
	}
	for i := 144; i <= 255; i++ {
		pngFlateFixedLitLens[i] = 9
		pngFlateFixedLitCodes[i] = bits.Reverse16(uint16(400+(i-144))) >> 7
	}
	for i := 256; i <= 279; i++ {
		pngFlateFixedLitLens[i] = 7
		pngFlateFixedLitCodes[i] = bits.Reverse16(uint16(i-256)) >> 9
	}
	for i := 280; i <= 287; i++ {
		pngFlateFixedLitLens[i] = 8
		pngFlateFixedLitCodes[i] = bits.Reverse16(uint16(192+(i-280))) >> 8
	}
	for i := range 30 {
		pngFlateFixedDistCode[i] = bits.Reverse16(uint16(i)) >> 11
	}
}

// acquirePNGFlateWriter 从sync.Pool借出并重置PNG感知DEFLATE编码器
// 入参: w 目标输出流, level 压缩级别(1..9)
// 返回: *pngFlateWriter 编码器实例
func acquirePNGFlateWriter(w io.Writer, level int) *pngFlateWriter {
	if v := pngFlateWriterPool.Get(); v != nil {
		fw := v.(*pngFlateWriter)
		fw.setLevel(level)
		fw.reset(w)
		return fw
	}
	return newPNGFlateWriter(w, level)
}

// releasePNGFlateWriter 解绑输出流并归还DEFLATE编码器至sync.Pool
// 入参: fw 编码器实例
func releasePNGFlateWriter(fw *pngFlateWriter) {
	if fw == nil {
		return
	}
	fw.reset(io.Discard)
	pngFlateWriterPool.Put(fw)
}

// reset 重置位写入器至新输出流并清空累加器与错误状态
// 入参: dst 目标输出流
func (b *pngFlateBitWriter) reset(dst io.Writer) {
	b.dst = dst
	b.bits = 0
	b.nbits = 0
	b.n = 0
	b.err = nil
}

// writeBits 将低n位比特追加至64位累加器并在满32位时批量落盘至内部缓冲
// 入参: val 待写入比特值, n 有效比特宽度(0..32)
func (b *pngFlateBitWriter) writeBits(val uint64, n uint) {
	b.bits |= val << b.nbits
	b.nbits += n
	if b.nbits >= 32 {
		binary.LittleEndian.PutUint32(b.buf[b.n:], uint32(b.bits))
		b.n += 4
		b.bits >>= 32
		b.nbits -= 32
		if b.n >= pngFlateBitBufSize {
			b.flushBuf()
		}
	}
}

// writeByteDirect 向字节对齐后的缓冲直接写入单个字节
// 入参: v 字节值
func (b *pngFlateBitWriter) writeByteDirect(v byte) {
	b.buf[b.n] = v
	b.n++
	if b.n >= pngFlateBitBufSize {
		b.flushBuf()
	}
}

// alignByte 将累加器中残留比特补零对齐至整字节并写入内部缓冲
func (b *pngFlateBitWriter) alignByte() {
	for b.nbits >= 8 {
		b.buf[b.n] = byte(b.bits)
		b.n++
		b.bits >>= 8
		b.nbits -= 8
	}
	if b.nbits > 0 {
		b.buf[b.n] = byte(b.bits)
		b.n++
		b.bits = 0
		b.nbits = 0
	}
	if b.n >= pngFlateBitBufSize {
		b.flushBuf()
	}
}

// writeBytesAligned 在字节对齐状态下高速写出整段原始字节
// 入参: p 字节切片
func (b *pngFlateBitWriter) writeBytesAligned(p []byte) {
	if b.err != nil || len(p) == 0 {
		return
	}
	if b.n+len(p) <= pngFlateBitBufSize {
		copy(b.buf[b.n:], p)
		b.n += len(p)
		return
	}
	b.flushBuf()
	if b.err != nil {
		return
	}
	if len(p) < pngFlateBitBufSize {
		copy(b.buf[:], p)
		b.n = len(p)
		return
	}
	_, b.err = b.dst.Write(p)
}

// flushBuf 将内部字节缓冲刷入底层io.Writer
func (b *pngFlateBitWriter) flushBuf() {
	if b.n == 0 {
		return
	}
	if b.err != nil {
		b.n = 0
		return
	}
	_, b.err = b.dst.Write(b.buf[:b.n])
	b.n = 0
}

// flushAligned 对齐当前比特并刷出全部内部缓冲字节
// 返回: error 写入错误
func (b *pngFlateBitWriter) flushAligned() error {
	b.alignByte()
	b.flushBuf()
	return b.err
}

// pngFlateDistCode 返回距离值(1..32768)对应的RFC 1951距离码索引(0..29)
// 入参: dist 回溯距离(1..32768)
// 返回: uint8 距离码索引
func pngFlateDistCode(dist uint32) uint8 {
	d := dist - 1
	if d < 256 {
		return pngFlateDistCodeLo[d]
	}
	return pngFlateDistCodeHi[d>>7]
}

// buildCodeLengths 构建满足RFC 1951最大码长限制与Kraft完备性的最优规范Huffman码长表
// 入参: freq 符号频次切片, maxBits 最大允许码长, lens 输出码长切片
func (hs *pngFlateHuffScratch) buildCodeLengths(freq []uint32, maxBits int, lens []uint8) {
	clear(lens)
	m := 0
	for i, f := range freq {
		if f > 0 {
			hs.active[m] = pngFlateSymFreq{sym: uint16(i), freq: f}
			m++
		}
	}
	if m == 0 {
		return
	}
	if m == 1 {
		lens[hs.active[0].sym] = 1
		return
	}
	active := hs.active[:m]
	for i := 1; i < m; i++ {
		v := active[i]
		j := i - 1
		for j >= 0 && (active[j].freq > v.freq || (active[j].freq == v.freq && active[j].sym > v.sym)) {
			active[j+1] = active[j]
			j--
		}
		active[j+1] = v
	}
	for i := range m {
		hs.nodes[i] = pngFlateHuffNode{weight: uint64(active[i].freq), parent: -1}
	}
	li, ni, nextNode := 0, m, m
	for range m - 1 {
		var a, b int
		if li < m && (ni >= nextNode || hs.nodes[li].weight <= hs.nodes[ni].weight) {
			a = li
			li++
		} else {
			a = ni
			ni++
		}
		if li < m && (ni >= nextNode || hs.nodes[li].weight <= hs.nodes[ni].weight) {
			b = li
			li++
		} else {
			b = ni
			ni++
		}
		hs.nodes[a].parent = int16(nextNode)
		hs.nodes[b].parent = int16(nextNode)
		hs.nodes[nextNode] = pngFlateHuffNode{weight: hs.nodes[a].weight + hs.nodes[b].weight, parent: -1}
		nextNode++
	}
	hs.depth[nextNode-1] = 0
	for k := nextNode - 2; k >= 0; k-- {
		hs.depth[k] = hs.depth[hs.nodes[k].parent] + 1
	}
	var blCount [16]int
	for i := range m {
		d := int(hs.depth[i])
		if d > maxBits {
			d = maxBits
		}
		blCount[d]++
	}
	kraft := 0
	for b := 1; b <= maxBits; b++ {
		kraft += blCount[b] << (maxBits - b)
	}
	excess := kraft - (1 << maxBits)
	for excess > 0 {
		b := maxBits - 1
		for b > 0 && blCount[b] == 0 {
			b--
		}
		blCount[b]--
		blCount[b+1] += 2
		blCount[maxBits]--
		excess--
	}
	idx := m - 1
	for b := 1; b <= maxBits; b++ {
		for range blCount[b] {
			lens[active[idx].sym] = uint8(b)
			idx--
		}
	}
}

// pngFlateAssignCanonicalCodes 按RFC 1951规范从码长表分配LSB-first位反转后的Huffman码字
// 入参: lens 码长切片, maxBits 最大码长, codes 输出码字切片
func pngFlateAssignCanonicalCodes(lens []uint8, maxBits int, codes []uint16) {
	var blCount [16]uint16
	for _, l := range lens {
		if l > 0 {
			blCount[l]++
		}
	}
	var nextCode [16]uint16
	code := uint16(0)
	for b := 1; b <= maxBits; b++ {
		code = (code + blCount[b-1]) << 1
		nextCode[b] = code
	}
	for i, l := range lens {
		if l > 0 {
			c := nextCode[l]
			nextCode[l]++
			codes[i] = bits.Reverse16(c) >> (16 - l)
		} else {
			codes[i] = 0
		}
	}
}

// encodeTreeRLE 将拼接后的字面量与距离码长序列执行RFC 1951游程编码并统计CL符号频次
// 入参: litLens 字面量码长, nLit 字面量表长, distLens 距离码长, nDist 距离表长
// 返回: int RLE指令条数
func (hs *pngFlateHuffScratch) encodeTreeRLE(litLens []uint8, nLit int, distLens []uint8, nDist int) int {
	clear(hs.clFreq[:])
	total := nLit + nDist
	var seq [286 + 30]uint8
	copy(seq[:nLit], litLens[:nLit])
	copy(seq[nLit:total], distLens[:nDist])
	n := 0
	i := 0
	for i < total {
		v := seq[i]
		run := 1
		for i+run < total && seq[i+run] == v {
			run++
		}
		i += run
		if v == 0 {
			for run >= 11 {
				c := min(run, 138)
				hs.rleSym[n] = 18
				hs.rleExtra[n] = uint8(c - 11)
				hs.clFreq[18]++
				n++
				run -= c
			}
			if run >= 3 {
				hs.rleSym[n] = 17
				hs.rleExtra[n] = uint8(run - 3)
				hs.clFreq[17]++
				n++
				run = 0
			}
			for range run {
				hs.rleSym[n] = 0
				hs.rleExtra[n] = 0
				hs.clFreq[0]++
				n++
			}
			continue
		}
		hs.rleSym[n] = v
		hs.rleExtra[n] = 0
		hs.clFreq[v]++
		n++
		run--
		for run >= 3 {
			c := min(run, 6)
			hs.rleSym[n] = 16
			hs.rleExtra[n] = uint8(c - 3)
			hs.clFreq[16]++
			n++
			run -= c
		}
		for range run {
			hs.rleSym[n] = v
			hs.rleExtra[n] = 0
			hs.clFreq[v]++
			n++
		}
	}
	return n
}

// pngFlateWriteSeqs 直接从原始窗口切片零拷贝读取字面量并结合无分支64位累加器高速写出全部LZ77序列与EOB
// 入参: bw 比特写入器, seqs 紧凑序列切片, raw 块原始字节切片, litCodes 字面量码字, litLens 字面量码长, distCodes 距离码字, distLens 距离码长
func pngFlateWriteSeqs(bw *pngFlateBitWriter, seqs []pngFlateLZSeq, raw []byte, litCodes []uint16, litLens []uint8, distCodes []uint16, distLens []uint8) {
	var litPack [256]uint32
	for i := range 256 {
		litPack[i] = uint32(litCodes[i]) | uint32(litLens[i])<<16
	}
	var lenPack [29]uint32
	for i := range 29 {
		lenPack[i] = uint32(litCodes[257+i]) | uint32(litLens[257+i])<<16 | uint32(pngFlateLenExtra[i])<<24
	}
	var distPack [30]uint32
	if distLens != nil {
		for i := range 30 {
			distPack[i] = uint32(distCodes[i]) | uint32(distLens[i])<<16 | uint32(pngFlateDistExtra[i])<<24
		}
	} else {
		for i := range 30 {
			distPack[i] = uint32(distCodes[i]) | 5<<16 | uint32(pngFlateDistExtra[i])<<24
		}
	}
	acc := bw.bits
	nb := bw.nbits
	n := bw.n
	buf := bw.buf[:]
	for nb >= 8 {
		buf[n] = byte(acc)
		n++
		acc >>= 8
		nb -= 8
	}
	rp := 0
	nSeq := len(seqs)
	for si := 0; ; si++ {
		var ll int
		if si < nSeq {
			ll = int(seqs[si].litLen)
		} else {
			ll = len(raw) - rp
		}
		for ll > 0 {
			if n >= pngFlateBitBufSize {
				bw.n = n
				bw.flushBuf()
				if bw.err != nil {
					return
				}
				n = bw.n
			}
			chunk := ll
			if chunk > 64 {
				chunk = 64
			}
			lit := raw[rp : rp+chunk]
			rp += chunk
			ll -= chunk
			li := 0
			for ; li+3 <= chunk; li += 3 {
				p0 := litPack[lit[li]]
				p1 := litPack[lit[li+1]]
				p2 := litPack[lit[li+2]]
				l0 := uint(p0 >> 16)
				l1 := uint(p1 >> 16)
				l2 := uint(p2 >> 16)
				c01 := uint64(uint16(p0)) | (uint64(uint16(p1)) << l0)
				acc |= (c01 | (uint64(uint16(p2)) << (l0 + l1))) << nb
				nb += l0 + l1 + l2
				binary.LittleEndian.PutUint64(buf[n:], acc)
				adv := nb >> 3
				n += int(adv)
				acc >>= adv << 3
				nb &= 7
			}
			for ; li < chunk; li++ {
				p := litPack[lit[li]]
				acc |= uint64(uint16(p)) << nb
				nb += uint(p >> 16)
				binary.LittleEndian.PutUint64(buf[n:], acc)
				adv := nb >> 3
				n += int(adv)
				acc >>= adv << 3
				nb &= 7
			}
		}
		if si == nSeq {
			break
		}
		if n >= pngFlateBitBufSize {
			bw.n = n
			bw.flushBuf()
			if bw.err != nil {
				return
			}
			n = bw.n
		}
		s := seqs[si]
		ml := uint32(s.matchLen)
		rp += int(ml)
		lc := pngFlateLenSymTable[ml-3]
		lp := lenPack[lc]
		lLen := uint((lp >> 16) & 0xFF)
		le := uint(lp >> 24)
		lVal := uint64(uint16(lp)) | (uint64(ml-uint32(pngFlateLenBase[lc])) << lLen)
		dist := uint32(s.dist)
		dc := pngFlateDistCode(dist)
		dp := distPack[dc]
		dl := uint((dp >> 16) & 0xFF)
		de := uint(dp >> 24)
		dVal := uint64(uint16(dp)) | (uint64(dist-uint32(pngFlateDistBase[dc])) << dl)
		lBits := lLen + le
		acc |= (lVal | (dVal << lBits)) << nb
		nb += lBits + dl + de
		binary.LittleEndian.PutUint64(buf[n:], acc)
		adv := nb >> 3
		n += int(adv)
		acc >>= adv << 3
		nb &= 7
	}
	if n >= pngFlateBitBufSize {
		bw.n = n
		bw.flushBuf()
		n = bw.n
	}
	acc |= uint64(litCodes[256]) << nb
	nb += uint(litLens[256])
	binary.LittleEndian.PutUint64(buf[n:], acc)
	adv := nb >> 3
	n += int(adv)
	acc >>= adv << 3
	nb &= 7
	bw.bits = acc
	bw.nbits = nb
	bw.n = n
	if n >= pngFlateBitBufSize {
		bw.flushBuf()
	}
}

// writeOptimalBlock 在Stored、Fixed与Dynamic三种RFC 1951块格式中精确择优并写出比特流
// 入参: bw 比特写入器, seqs 压缩序列切片, raw 原始未压缩字节, litFreq 字面量频次, distFreq 距离频次, eof 是否终结块
func (hs *pngFlateHuffScratch) writeOptimalBlock(bw *pngFlateBitWriter, seqs []pngFlateLZSeq, raw []byte, litFreq *[286]uint32, distFreq *[30]uint32, eof bool) {
	litFreq[256] = 1
	var extraBits uint64
	var fixedDataBits uint64
	for i := range 256 {
		if f := litFreq[i]; f > 0 {
			fixedDataBits += uint64(f) * uint64(pngFlateFixedLitLens[i])
		}
	}
	fixedDataBits += uint64(pngFlateFixedLitLens[256])
	for i := range 29 {
		if f := litFreq[257+i]; f > 0 {
			fixedDataBits += uint64(f) * uint64(pngFlateFixedLitLens[257+i])
			extraBits += uint64(f) * uint64(pngFlateLenExtra[i])
		}
	}
	var distCount uint64
	for i := range 30 {
		if f := distFreq[i]; f > 0 {
			distCount += uint64(f)
			extraBits += uint64(f) * uint64(pngFlateDistExtra[i])
		}
	}
	fixedTotalBits := 3 + fixedDataBits + distCount*5 + extraBits
	numStored := max(1, (len(raw)+65534)/65535)
	padBits := (8 - ((bw.nbits + 3) & 7)) & 7
	storedTotalBits := 3 + uint64(padBits) + 32 + uint64(numStored-1)*40 + uint64(len(raw))*8
	dynTotalBits := ^uint64(0)
	var nLit, nDist, nCL, rleLen int
	if len(raw) > 8 {
		hs.buildCodeLengths(litFreq[:], 15, hs.litLens[:])
		hs.buildCodeLengths(distFreq[:], 15, hs.distLens[:])
		nLit = 286
		for nLit > 257 && hs.litLens[nLit-1] == 0 {
			nLit--
		}
		nDist = 30
		for nDist > 1 && hs.distLens[nDist-1] == 0 {
			nDist--
		}
		rleLen = hs.encodeTreeRLE(hs.litLens[:], nLit, hs.distLens[:], nDist)
		hs.buildCodeLengths(hs.clFreq[:], 7, hs.clLens[:])
		nCL = 19
		for nCL > 4 && hs.clLens[pngFlateCLOrder[nCL-1]] == 0 {
			nCL--
		}
		var headerBits uint64 = 3 + 14 + uint64(nCL)*3
		for i := range 19 {
			if f := hs.clFreq[i]; f > 0 {
				headerBits += uint64(f) * uint64(hs.clLens[i])
			}
		}
		headerBits += uint64(hs.clFreq[16])*2 + uint64(hs.clFreq[17])*3 + uint64(hs.clFreq[18])*7
		var dynDataBits uint64
		for i := range nLit {
			if f := litFreq[i]; f > 0 {
				dynDataBits += uint64(f) * uint64(hs.litLens[i])
			}
		}
		for i := range nDist {
			if f := distFreq[i]; f > 0 {
				dynDataBits += uint64(f) * uint64(hs.distLens[i])
			}
		}
		dynTotalBits = headerBits + dynDataBits + extraBits
	}
	var finalBit uint64
	if eof {
		finalBit = 1
	}
	if storedTotalBits <= fixedTotalBits && storedTotalBits <= dynTotalBits {
		rem := raw
		for {
			chunkLen := min(len(rem), 65535)
			var fb uint64
			if eof && chunkLen == len(rem) {
				fb = 1
			}
			bw.writeBits(fb, 3)
			bw.alignByte()
			n := uint16(chunkLen)
			nn := ^n
			bw.writeByteDirect(byte(n))
			bw.writeByteDirect(byte(n >> 8))
			bw.writeByteDirect(byte(nn))
			bw.writeByteDirect(byte(nn >> 8))
			bw.writeBytesAligned(rem[:chunkLen])
			rem = rem[chunkLen:]
			if len(rem) == 0 {
				break
			}
		}
		return
	}
	if fixedTotalBits <= dynTotalBits {
		bw.writeBits(finalBit|(1<<1), 3)
		pngFlateWriteSeqs(bw, seqs, raw, pngFlateFixedLitCodes[:], pngFlateFixedLitLens[:], pngFlateFixedDistCode[:], nil)
		return
	}
	pngFlateAssignCanonicalCodes(hs.litLens[:nLit], 15, hs.litCodes[:nLit])
	pngFlateAssignCanonicalCodes(hs.distLens[:nDist], 15, hs.distCodes[:nDist])
	pngFlateAssignCanonicalCodes(hs.clLens[:], 7, hs.clCodes[:])
	bw.writeBits(finalBit|(2<<1), 3)
	bw.writeBits(uint64(nLit-257), 5)
	bw.writeBits(uint64(nDist-1), 5)
	bw.writeBits(uint64(nCL-4), 4)
	for i := range nCL {
		bw.writeBits(uint64(hs.clLens[pngFlateCLOrder[i]]), 3)
	}
	for i := range rleLen {
		sym := hs.rleSym[i]
		bw.writeBits(uint64(hs.clCodes[sym]), uint(hs.clLens[sym]))
		switch sym {
		case 16:
			bw.writeBits(uint64(hs.rleExtra[i]), 2)
		case 17:
			bw.writeBits(uint64(hs.rleExtra[i]), 3)
		case 18:
			bw.writeBits(uint64(hs.rleExtra[i]), 7)
		}
	}
	pngFlateWriteSeqs(bw, seqs, raw, hs.litCodes[:], hs.litLens[:], hs.distCodes[:], hs.distLens[:])
}

// newPNGFlateWriter 创建指定压缩级别(1..9)的PNG感知DEFLATE编码器
// 入参: w 目标输出流, level 压缩级别
// 返回: *pngFlateWriter 编码器实例
func newPNGFlateWriter(w io.Writer, level int) *pngFlateWriter {
	level = pngFlateClampLevel(level)
	winSize := pngFlateWinBufFast
	seqCap := 16384
	if level >= 6 {
		winSize = pngFlateWinBufDeep
		seqCap = 32768
	} else if level >= 4 {
		winSize = pngFlateWinBufMed
		seqCap = 24576
	}
	wr := &pngFlateWriter{
		level:       level,
		win:         make([]byte, winSize),
		absBase:     pngFlateAbsBaseInit,
		minValidAbs: pngFlateAbsBaseInit,
		seqs:        make([]pngFlateLZSeq, 0, seqCap),
	}
	if level >= 6 {
		wr.table4 = make([]uint32, pngFlateHash4Size)
		wr.prev = make([]uint32, pngFlateWindowSize)
	} else if level >= 4 {
		wr.table2 = make([]uint32, pngFlateHashSize*2)
	}
	wr.bw.reset(w)
	return wr
}

// pngFlateClampLevel 将压缩级别规范至有效区间[1..9]
// 入参: level 原始压缩级别
// 返回: int 规范压缩级别
func pngFlateClampLevel(level int) int {
	if level < 1 {
		return 1
	}
	if level > 9 {
		return 9
	}
	return level
}

// pngFlateMode 返回压缩级别对应的内部编码模式编号(0:Fast1..3, 1:Med4..5, 2:Chain6..9)
// 入参: level 压缩级别
// 返回: int 模式编号
func pngFlateMode(level int) int {
	if level >= 6 {
		return 2
	}
	if level >= 4 {
		return 1
	}
	return 0
}

// maxBlockBytes 返回当前压缩级别对应的动态块最大原始字节数
// 返回: int 块字节上限
func (w *pngFlateWriter) maxBlockBytes() int {
	if w.level >= 6 {
		return pngFlateMaxBlockDeep
	}
	if w.level >= 4 {
		return pngFlateMaxBlockMed
	}
	return pngFlateMaxBlockFast
}

// absBaseResetLimit 返回当前压缩级别对应的绝对偏移重置上限
// 返回: uint32 重置上限
func (w *pngFlateWriter) absBaseResetLimit() uint32 {
	if w.level >= 4 {
		return pngFlateAbsBaseResetDeep
	}
	return pngFlateAbsBaseResetFast
}

// clearHashTables 清空当前编码器持有的全部哈希表与链数组
func (w *pngFlateWriter) clearHashTables() {
	clear(w.table[:])
	if len(w.table2) > 0 {
		clear(w.table2)
	}
	if len(w.table4) > 0 {
		clear(w.table4)
	}
	if len(w.prev) > 0 {
		clear(w.prev)
	}
}

// setLevel 切换压缩级别并在模式边界失效旧哈希状态与按需分配对应哈希结构
// 入参: level 新压缩级别(1..9)
func (w *pngFlateWriter) setLevel(level int) {
	level = pngFlateClampLevel(level)
	if pngFlateMode(w.level) != pngFlateMode(level) {
		w.clearHashTables()
		w.absBase = pngFlateAbsBaseInit
		w.minValidAbs = pngFlateAbsBaseInit + uint32(w.pos)
	}
	w.level = level
	if level >= 6 {
		if len(w.win) < pngFlateWinBufDeep {
			nw := make([]byte, pngFlateWinBufDeep)
			copy(nw, w.win[:w.pos])
			w.win = nw
		}
		if len(w.table4) == 0 {
			w.table4 = make([]uint32, pngFlateHash4Size)
		}
		if len(w.prev) == 0 {
			w.prev = make([]uint32, pngFlateWindowSize)
		}
	} else if level >= 4 {
		if len(w.win) < pngFlateWinBufMed {
			nw := make([]byte, pngFlateWinBufMed)
			copy(nw, w.win[:w.pos])
			w.win = nw
		}
		if len(w.table2) == 0 {
			w.table2 = make([]uint32, pngFlateHashSize*2)
		}
	}
}

// reset 重置编码器至新输出流，通过单调逻辑偏移O(1)失效旧哈希表
// 入参: dst 新目标输出流
func (w *pngFlateWriter) reset(dst io.Writer) {
	w.bw.reset(dst)
	nextBase := w.absBase + uint32(w.pos) + pngFlateWindowSize + 1
	if nextBase > w.absBaseResetLimit() || nextBase < w.absBase {
		w.clearHashTables()
		nextBase = pngFlateAbsBaseInit
	}
	w.absBase = nextBase
	w.minValidAbs = nextBase
	w.pos = 0
	w.blockStart = 0
	w.pendingLit = 0
	w.seqs = w.seqs[:0]
	clear(w.litFreq[:])
	clear(w.distFreq[:])
	w.miss = 0
}

// pngFlateAddLitFreq 按4字节展开统计连续字面量字节的出现频次
// 入参: litFreq 频次表指针, lit 字面量字节切片
func pngFlateAddLitFreq(litFreq *[286]uint32, lit []byte) {
	n := len(lit)
	i := 0
	for ; i+4 <= n; i += 4 {
		litFreq[lit[i]]++
		litFreq[lit[i+1]]++
		litFreq[lit[i+2]]++
		litFreq[lit[i+3]]++
	}
	for ; i < n; i++ {
		litFreq[lit[i]]++
	}
}

// emitCurrentBlock 按Stored/Fixed/Dynamic自适应择优写出当前累积块，不搬移窗口内存
// 入参: eof 是否为最终块
// 返回: error 写入错误
func (w *pngFlateWriter) emitCurrentBlock(eof bool) error {
	raw := w.win[w.blockStart:w.pos]
	w.huff.writeOptimalBlock(&w.bw, w.seqs, raw, &w.litFreq, &w.distFreq, eof)
	w.seqs = w.seqs[:0]
	w.pendingLit = 0
	clear(w.litFreq[:])
	clear(w.distFreq[:])
	w.blockStart = w.pos
	return w.bw.err
}

// maybeSlideWindow 在块边界且历史超过32KB时滑动窗口仅保留最近32KB历史字节
func (w *pngFlateWriter) maybeSlideWindow() {
	if w.blockStart != w.pos || w.pos <= pngFlateWindowSize {
		return
	}
	shift := w.pos - pngFlateWindowSize
	copy(w.win[:pngFlateWindowSize], w.win[shift:w.pos])
	w.pos = pngFlateWindowSize
	w.blockStart = pngFlateWindowSize
	w.absBase += uint32(shift)
	if w.absBase > w.absBaseResetLimit() {
		w.clearHashTables()
		w.absBase = pngFlateAbsBaseInit
		w.minValidAbs = pngFlateAbsBaseInit + uint32(w.pos)
	}
}

// write 压缩写入字节流，满块时自动自适应择优写出标准DEFLATE块
// 入参: p 待压缩字节切片
// 返回: int 已处理字节数, error 写入错误
func (w *pngFlateWriter) write(p []byte) (int, error) {
	if w.bw.err != nil {
		return 0, w.bw.err
	}
	maxBlk := w.maxBlockBytes()
	total := len(p)
	for len(p) > 0 {
		if w.blockStart == w.pos && w.pos > pngFlateWindowSize {
			w.maybeSlideWindow()
		}
		avail := min(maxBlk-(w.pos-w.blockStart), len(w.win)-16-w.pos)
		if avail <= 0 || len(w.seqs) >= pngFlateMaxSeqs-256 {
			if err := w.emitCurrentBlock(false); err != nil {
				return total - len(p), err
			}
			w.maybeSlideWindow()
			avail = min(maxBlk, len(w.win)-16-w.pos)
		}
		n := min(len(p), avail)
		start := w.pos
		end := start + n
		copy(w.win[start:end], p[:n])
		if w.level >= 6 {
			w.compressChain(start, end)
		} else if w.level >= 4 {
			w.compressMedium(start, end)
		} else {
			w.compressFast(start, end)
		}
		p = p[n:]
		if w.pos-w.blockStart >= maxBlk || len(w.seqs) >= pngFlateMaxSeqs-256 {
			if err := w.emitCurrentBlock(false); err != nil {
				return total - len(p), err
			}
			w.maybeSlideWindow()
		}
	}
	return total, w.bw.err
}

// writeZeroUpRow 对相同相邻PNG扫描行O(1)直发[2,0]与(len=258,dist=1)标准匹配序列并精确维护滑动窗口
// 入参: rowLen 扫描行像素字节数（不含1字节滤镜类型头）
// 返回: error 写入错误
func (w *pngFlateWriter) writeZeroUpRow(rowLen int) error {
	if w.bw.err != nil {
		return w.bw.err
	}
	if rowLen <= 0 {
		_, err := w.write([]byte{2})
		return err
	}
	maxBlk := w.maxBlockBytes()
	if w.blockStart == w.pos && w.pos > pngFlateWindowSize {
		w.maybeSlideWindow()
	}
	if maxBlk-(w.pos-w.blockStart) < 2 || len(w.win)-16-w.pos < 2 || len(w.seqs) >= pngFlateMaxSeqs-256 {
		if err := w.emitCurrentBlock(false); err != nil {
			return err
		}
		w.maybeSlideWindow()
	}
	w.win[w.pos] = 2
	w.win[w.pos+1] = 0
	w.pos += 2
	w.pendingLit += 2
	w.litFreq[2]++
	w.litFreq[0]++
	w.miss = 0
	rem := rowLen - 1
	for rem > 0 {
		if w.blockStart == w.pos && w.pos > pngFlateWindowSize {
			w.maybeSlideWindow()
		}
		avail := min(maxBlk-(w.pos-w.blockStart), len(w.win)-16-w.pos)
		if avail <= 0 || len(w.seqs) >= pngFlateMaxSeqs-256 {
			if err := w.emitCurrentBlock(false); err != nil {
				return err
			}
			w.maybeSlideWindow()
			avail = min(maxBlk, len(w.win)-16-w.pos)
		}
		chunk := min(rem, avail)
		clear(w.win[w.pos : w.pos+chunk])
		w.pos += chunk
		rem -= chunk
		left := chunk
		for left >= pngFlateMinMatch {
			ml := min(left, pngFlateMaxMatch)
			w.seqs = append(w.seqs, pngFlateLZSeq{litLen: uint32(w.pendingLit), matchLen: uint16(ml), dist: 1})
			w.pendingLit = 0
			w.litFreq[257+int(pngFlateLenSymTable[ml-3])]++
			w.distFreq[0]++
			left -= ml
		}
		if left > 0 {
			w.pendingLit += left
			w.litFreq[0] += uint32(left)
		}
	}
	if w.pos-w.blockStart >= maxBlk || len(w.seqs) >= pngFlateMaxSeqs-256 {
		if err := w.emitCurrentBlock(false); err != nil {
			return err
		}
		w.maybeSlideWindow()
	}
	return w.bw.err
}

// flush 写出当前块并追加RFC 1951字节对齐同步空Stored块以支持多条带流式拼接
// 返回: error 写入错误
func (w *pngFlateWriter) flush() error {
	if w.bw.err != nil {
		return w.bw.err
	}
	if w.pos > w.blockStart {
		if err := w.emitCurrentBlock(false); err != nil {
			return err
		}
		w.maybeSlideWindow()
	}
	w.bw.writeBits(0, 3)
	w.bw.alignByte()
	w.bw.writeByteDirect(0x00)
	w.bw.writeByteDirect(0x00)
	w.bw.writeByteDirect(0xFF)
	w.bw.writeByteDirect(0xFF)
	w.bw.flushBuf()
	return w.bw.err
}

// close 写出终结块(BFINAL=1)并刷出全部残留比特至底层输出流
// 返回: error 写入错误
func (w *pngFlateWriter) close() error {
	if w.bw.err != nil {
		return w.bw.err
	}
	if w.pos > w.blockStart {
		if err := w.emitCurrentBlock(true); err != nil {
			return err
		}
	} else {
		w.bw.writeBits(1|(1<<1), 3)
		w.bw.writeBits(uint64(pngFlateFixedLitCodes[256]), uint(pngFlateFixedLitLens[256]))
	}
	return w.bw.flushAligned()
}

// compressFast 执行Level 1..5零字面量拷贝高速PNG感知LZ77压缩（64KB 14-bit带12-bit指纹单哈希表+64位融合匹配+自适应步长）
// 入参: start 起始窗口索引, end 终止窗口索引
func (w *pngFlateWriter) compressFast(start, end int) {
	win := w.win[:end+8]
	pos := start
	limit := end - 8
	absBase := w.absBase
	minAbs := max(w.minValidAbs, absBase)
	minCand := int(minAbs - absBase)
	skipShift := uint(5)
	maxMiss := uint32(48)
	shortMissStep := uint32(1)
	switch w.level {
	case 1:
		skipShift, maxMiss, shortMissStep = 4, 384, 8
	case 2:
		skipShift, maxMiss, shortMissStep = 4, 256, 6
	case 3:
		skipShift, maxMiss, shortMissStep = 5, 256, 4
	case 4:
		skipShift, maxMiss, shortMissStep = 5, 128, 2
	}
	insertDense := w.level >= 5
	insertTail := w.level >= 4
	table := &w.table
	litFreq := &w.litFreq
	distFreq := &w.distFreq
	seqs := w.seqs
	pendingLit := w.pendingLit
	nextEmit := start
	miss := w.miss
	if pos <= limit {
		h0 := binary.LittleEndian.Uint32(win[pos:]) * pngFlateHashMult
		table[h0>>pngFlateHashShift] = (h0 << 20) | (absBase + uint32(pos))
		pos++
	}
	for pos <= limit {
		s := pos
		var dist int
		var cand int
		var matchDiff uint64
		found := false
		for s <= limit {
			cv := binary.LittleEndian.Uint64(win[s:])
			hv := uint32(cv) * pngFlateHashMult
			h := hv >> pngFlateHashShift
			tag := hv << 20
			curAbs := absBase + uint32(s)
			entry := table[h]
			table[h] = tag | curAbs
			if d := curAbs - (entry ^ tag); d-1 < pngFlateWindowSize && d <= curAbs-minAbs {
				c := s - int(d)
				diff := cv ^ binary.LittleEndian.Uint64(win[c:])
				if uint32(diff) == 0 && (d <= 256 || uint8(diff>>32) == 0) {
					dist = int(d)
					cand = c
					matchDiff = diff
					found = true
					break
				}
			}
			step := int(1 + (miss >> skipShift))
			if miss < maxMiss {
				miss += uint32(step)
			}
			s += step
		}
		if !found {
			break
		}
		back := false
		for s > nextEmit && cand > minCand && win[s-1] == win[cand-1] {
			s--
			cand--
			back = true
		}
		if nextEmit < s {
			pngFlateAddLitFreq(litFreq, win[nextEmit:s])
			pendingLit += s - nextEmit
		}
		maxRem := min(pngFlateMaxMatch, end-s)
		var ml int
		if !back {
			if matchDiff != 0 {
				ml = bits.TrailingZeros64(matchDiff) >> 3
			} else {
				ml = 8 + pngFlateExtendMatch(win, cand+8, s+8, maxRem-8)
			}
		} else if maxRem >= 12 {
			if diff := binary.LittleEndian.Uint64(win[cand+4:]) ^ binary.LittleEndian.Uint64(win[s+4:]); diff != 0 {
				ml = 4 + bits.TrailingZeros64(diff)>>3
			} else {
				ml = 12 + pngFlateExtendMatch(win, cand+12, s+12, maxRem-12)
			}
		} else {
			ml = 4 + pngFlateExtendMatch(win, cand+4, s+4, maxRem-4)
		}
		seqs = append(seqs, pngFlateLZSeq{litLen: uint32(pendingLit), matchLen: uint16(ml), dist: uint16(dist)})
		pendingLit = 0
		litFreq[257+int(pngFlateLenSymTable[ml-3])]++
		distFreq[pngFlateDistCode(uint32(dist))]++
		nextPos := s + ml
		if ml >= 7 {
			miss = 0
			if insertDense && ml >= 8 && nextPos-3 <= limit && nextPos-3 > s {
				for p1 := nextPos - 3; p1 < nextPos && p1 <= limit; p1++ {
					hv1 := binary.LittleEndian.Uint32(win[p1:]) * pngFlateHashMult
					table[hv1>>pngFlateHashShift] = (hv1 << 20) | (absBase + uint32(p1))
				}
			} else if insertTail && nextPos-2 <= limit {
				p1 := nextPos - 2
				hv1 := binary.LittleEndian.Uint32(win[p1:]) * pngFlateHashMult
				table[hv1>>pngFlateHashShift] = (hv1 << 20) | (absBase + uint32(p1))
			}
		} else if miss < maxMiss {
			miss += shortMissStep
		}
		nextEmit = nextPos
		pos = nextPos
	}
	if nextEmit < end {
		pngFlateAddLitFreq(litFreq, win[nextEmit:end])
		pendingLit += end - nextEmit
	}
	w.seqs = seqs
	w.pendingLit = pendingLit
	w.pos = end
	w.miss = miss
}

// compressMedium 执行Level 4..5零闭包2-slot同缓存行4B哈希与零游程快路LZ77压缩
// 入参: start 起始窗口索引, end 终止窗口索引
func (w *pngFlateWriter) compressMedium(start, end int) {
	win := w.win[:end+8]
	pos := start
	limit := end - 8
	absBase := w.absBase
	minAbs := max(w.minValidAbs, absBase)
	minCand := int(minAbs - absBase)
	maxMiss := uint32(128)
	shortMissStep := uint32(2)
	insertHead := false
	if w.level >= 5 {
		maxMiss = 64
		shortMissStep = 1
		insertHead = true
	}
	tab2 := w.table2[:pngFlateHashSize*2]
	litFreq := &w.litFreq
	distFreq := &w.distFreq
	seqs := w.seqs
	pendingLit := w.pendingLit
	nextEmit := start
	miss := w.miss
	for pos <= limit {
		s := pos
		bestLen := 0
		bestDist := 0
		for s <= limit {
			cv := binary.LittleEndian.Uint64(win[s:])
			u4 := uint32(cv)
			if u4 == 0 && s > minCand && win[s-1] == 0 {
				maxRem := min(pngFlateMaxMatch, end-s)
				ml := 4
				for ml+8 <= maxRem && binary.LittleEndian.Uint64(win[s+ml:]) == 0 {
					ml += 8
				}
				for ml < maxRem && win[s+ml] == 0 {
					ml++
				}
				bestLen = ml
				bestDist = 1
				break
			}
			curAbs := absBase + uint32(s)
			base := ((u4 * pngFlateHashMult) >> pngFlateHashShift) << 1
			c0, c1 := tab2[base], tab2[base+1]
			tab2[base+1] = c0
			tab2[base] = curAbs
			maxRem := min(pngFlateMaxMatch, end-s)
			if d0 := curAbs - c0; d0-1 < pngFlateWindowSize && d0 <= curAbs-minAbs {
				p0 := s - int(d0)
				if diff := cv ^ binary.LittleEndian.Uint64(win[p0:]); uint32(diff) == 0 && (d0 <= 256 || uint8(diff>>32) == 0) {
					var ml int
					if diff != 0 {
						ml = bits.TrailingZeros64(diff) >> 3
					} else {
						ml = 8 + pngFlateExtendMatch(win, p0+8, s+8, maxRem-8)
					}
					if ml > maxRem {
						ml = maxRem
					}
					bestLen = ml
					bestDist = int(d0)
					if bestLen >= 12 || bestLen >= maxRem {
						break
					}
				}
			}
			if d1 := curAbs - c1; d1-1 < pngFlateWindowSize && d1 <= curAbs-minAbs {
				p1 := s - int(d1)
				if diff := cv ^ binary.LittleEndian.Uint64(win[p1:]); uint32(diff) == 0 && (d1 <= 256 || uint8(diff>>32) == 0) {
					var ml int
					if diff != 0 {
						ml = bits.TrailingZeros64(diff) >> 3
					} else {
						ml = 8 + pngFlateExtendMatch(win, p1+8, s+8, maxRem-8)
					}
					if ml > maxRem {
						ml = maxRem
					}
					if ml > bestLen {
						bestLen = ml
						bestDist = int(d1)
					}
				}
			}
			if bestLen != 0 {
				break
			}
			step := int(1 + (miss >> 5))
			if miss < maxMiss {
				miss += uint32(step)
			}
			s += step
		}
		if bestLen == 0 {
			break
		}
		if bestDist > 1 {
			cand := s - bestDist
			for s > nextEmit && cand > minCand && win[s-1] == win[cand-1] && bestLen < pngFlateMaxMatch {
				s--
				cand--
				bestLen++
			}
		}
		if nextEmit < s {
			pngFlateAddLitFreq(litFreq, win[nextEmit:s])
			pendingLit += s - nextEmit
		}
		seqs = append(seqs, pngFlateLZSeq{litLen: uint32(pendingLit), matchLen: uint16(bestLen), dist: uint16(bestDist)})
		pendingLit = 0
		litFreq[257+int(pngFlateLenSymTable[bestLen-3])]++
		distFreq[pngFlateDistCode(uint32(bestDist))]++
		nextPos := s + bestLen
		if bestLen >= 7 {
			miss = 0
			if bestDist > 1 {
				if insertHead && bestLen >= 8 && s+1 <= limit {
					p1 := s + 1
					b1 := ((binary.LittleEndian.Uint32(win[p1:]) * pngFlateHashMult) >> pngFlateHashShift) << 1
					tab2[b1+1] = tab2[b1]
					tab2[b1] = absBase + uint32(p1)
				}
				if nextPos-2 <= limit && nextPos-2 > s+1 {
					p2 := nextPos - 2
					b2 := ((binary.LittleEndian.Uint32(win[p2:]) * pngFlateHashMult) >> pngFlateHashShift) << 1
					tab2[b2+1] = tab2[b2]
					tab2[b2] = absBase + uint32(p2)
				}
			} else if nextPos-1 <= limit {
				p1 := nextPos - 1
				b1 := ((binary.LittleEndian.Uint32(win[p1:]) * pngFlateHashMult) >> pngFlateHashShift) << 1
				tab2[b1+1] = tab2[b1]
				tab2[b1] = absBase + uint32(p1)
			}
		} else if miss < maxMiss {
			miss += shortMissStep
		}
		nextEmit = nextPos
		pos = nextPos
	}
	if nextEmit < end {
		pngFlateAddLitFreq(litFreq, win[nextEmit:end])
		pendingLit += end - nextEmit
	}
	w.seqs = seqs
	w.pendingLit = pendingLit
	w.pos = end
	w.miss = miss
}

// compressChain 执行Level 6..9 3B/4B双哈希深链与单步懒匹配LZ77压缩
// 入参: start 起始窗口索引, end 终止窗口索引
func (w *pngFlateWriter) compressChain(start, end int) {
	win := w.win[:end+8]
	pos := start
	limit := end - 3
	absBase := w.absBase
	minAbs := max(w.minValidAbs, absBase)
	maxChain := 16
	lazyChain := 8
	niceLen := 64
	maxDist3 := 8192
	insertLimit := 64
	switch w.level {
	case 7:
		maxChain, lazyChain, niceLen, maxDist3, insertLimit = 32, 16, 128, 8192, 96
	case 8:
		maxChain, lazyChain, niceLen, maxDist3, insertLimit = 64, 32, 192, 16384, 128
	case 9:
		maxChain, lazyChain, niceLen, maxDist3, insertLimit = 128, 64, 258, 16384, 258
	}
	prev := w.prev
	table3 := &w.table
	table4 := w.table4
	litFreq := &w.litFreq
	distFreq := &w.distFreq
	seqs := w.seqs
	pendingLit := w.pendingLit
	findBest := func(p, minLen, chainLimit int) (int, int) {
		u := binary.LittleEndian.Uint32(win[p:])
		curAbs := absBase + uint32(p)
		h3 := ((u & 0xFFFFFF) * pngFlateHash3Mult) >> pngFlateHash3Shift
		cand3Abs := table3[h3]
		table3[h3] = curAbs
		var cand4Abs uint32
		has4 := p+4 <= end
		if has4 {
			h4 := (u * pngFlateHash4Mult) >> pngFlateHash4Shift
			cand4Abs = table4[h4]
			prev[curAbs&pngFlateWindowMask] = cand4Abs
			table4[h4] = curAbs
		}
		bestLen := minLen
		bestDist := 0
		maxRem := min(pngFlateMaxMatch, end-p)
		if bestLen >= maxRem {
			return bestLen, 0
		}
		if bestLen < 3 && cand3Abs >= minAbs && curAbs > cand3Abs {
			d3 := int(curAbs - cand3Abs)
			if d3 <= maxDist3 {
				c3 := p - d3
				if win[c3] == win[p] && win[c3+1] == win[p+1] && win[c3+2] == win[p+2] {
					ml3 := 3 + pngFlateExtendMatch(win, c3+3, p+3, maxRem-3)
					bestLen = ml3
					bestDist = d3
					if bestLen >= niceLen || bestLen >= maxRem {
						return bestLen, bestDist
					}
				}
			}
		}
		if !has4 {
			return bestLen, bestDist
		}
		if bestLen >= 16 && chainLimit > 4 {
			chainLimit >>= 1
		}
		candAbs := cand4Abs
		for chain := 0; chain < chainLimit && candAbs >= minAbs && curAbs > candAbs; chain++ {
			dist := int(curAbs - candAbs)
			if dist > pngFlateWindowSize {
				break
			}
			cand := p - dist
			if win[cand+bestLen] == win[p+bestLen] && binary.LittleEndian.Uint32(win[cand:]) == u {
				ml := 4 + pngFlateExtendMatch(win, cand+4, p+4, maxRem-4)
				if ml > bestLen || (ml == bestLen && bestDist > 0 && dist < bestDist) {
					bestLen = ml
					bestDist = dist
					if bestLen >= niceLen || bestLen >= maxRem {
						break
					}
				}
			}
			nextAbs := prev[candAbs&pngFlateWindowMask]
			if nextAbs >= candAbs {
				break
			}
			candAbs = nextAbs
		}
		return bestLen, bestDist
	}
	for pos <= limit {
		ml, dist := findBest(pos, 2, maxChain)
		if dist > 0 {
			kStart := 1
			if ml < niceLen && pos+1 <= limit {
				ml2, dist2 := findBest(pos+1, ml, lazyChain)
				if dist2 > 0 && (ml2 > ml+1 || (ml2 == ml+1 && (dist2 < dist || ml == 3))) {
					litFreq[win[pos]]++
					pendingLit++
					pos++
					ml, dist = ml2, dist2
				} else {
					kStart = 2
				}
			}
			seqs = append(seqs, pngFlateLZSeq{litLen: uint32(pendingLit), matchLen: uint16(ml), dist: uint16(dist)})
			pendingLit = 0
			litFreq[257+int(pngFlateLenSymTable[ml-3])]++
			distFreq[pngFlateDistCode(uint32(dist))]++
			if ml <= insertLimit {
				for k := kStart; k < ml && pos+k <= limit; k++ {
					idx := pos + k
					u1 := binary.LittleEndian.Uint32(win[idx:])
					cAbs := absBase + uint32(idx)
					table3[((u1&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = cAbs
					if idx+4 <= end {
						h4 := (u1 * pngFlateHash4Mult) >> pngFlateHash4Shift
						prev[cAbs&pngFlateWindowMask] = table4[h4]
						table4[h4] = cAbs
					}
				}
			} else {
				tailStart := max(pos+kStart, pos+ml-3)
				for idx := tailStart; idx < pos+ml && idx <= limit; idx++ {
					u1 := binary.LittleEndian.Uint32(win[idx:])
					cAbs := absBase + uint32(idx)
					table3[((u1&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = cAbs
					if idx+4 <= end {
						h4 := (u1 * pngFlateHash4Mult) >> pngFlateHash4Shift
						prev[cAbs&pngFlateWindowMask] = table4[h4]
						table4[h4] = cAbs
					}
				}
			}
			pos += ml
			continue
		}
		litFreq[win[pos]]++
		pendingLit++
		pos++
	}
	if pos < end {
		pngFlateAddLitFreq(litFreq, win[pos:end])
		pendingLit += end - pos
	}
	w.seqs = seqs
	w.pendingLit = pendingLit
	w.pos = end
}

// pngFlateExtendMatch 使用8字节XOR与TrailingZeros64高速计算两段字节的最长公共前缀长度
// 入参: buf 窗口切片, a 历史起始索引, b 当前起始索引, maxLen 最大比较长度
// 返回: int 公共前缀长度
func pngFlateExtendMatch(buf []byte, a, b, maxLen int) int {
	n := 0
	for n+8 <= maxLen {
		diff := binary.LittleEndian.Uint64(buf[a+n:]) ^ binary.LittleEndian.Uint64(buf[b+n:])
		if diff != 0 {
			return n + bits.TrailingZeros64(diff)>>3
		}
		n += 8
	}
	for n < maxLen && buf[a+n] == buf[b+n] {
		n++
	}
	return n
}
