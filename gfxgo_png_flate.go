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
	"math/bits"
	"runtime"
	"sync"
)

// DEFLATE位流缓冲、32KB滑动窗口、64KB紧凑前瞻窗口、16-bit窗口内偏移哈希与14-bit 4路桶常量
const (
	pngFlateBitBufSize  = 8192
	pngFlateWindowSize  = 32768
	pngFlateWindowMask  = pngFlateWindowSize - 1
	pngFlateLookahead   = 16
	pngFlateRowAhead    = pngFlateMaxMatch + 2
	pngFlateMaxBlock    = 65535
	pngFlateStoreMax    = 65534
	pngFlateWinCap      = 65534
	pngFlateWinBufSize  = 65536 + 512
	pngFlateMaxSeqs     = 32768
	pngFlateMaxLits     = 98304
	pngFlateMaxPendLit  = 32000
	pngFlateInitSeqCap  = 8192
	pngFlateInitLitCap  = 32768
	pngFlateHashBits    = 15
	pngFlateHashSize    = 1 << pngFlateHashBits
	pngFlateHashShift   = 32 - pngFlateHashBits
	pngFlateHash3Bits   = 14
	pngFlateHash3Size   = 1 << pngFlateHash3Bits
	pngFlateHash3Shift  = 32 - pngFlateHash3Bits
	pngFlateMaxD3       = 16384
	pngFlateBucketBits  = 14
	pngFlateBucketSlots = (1 << pngFlateBucketBits) * 4
	pngFlateBucketShift = 32 - pngFlateBucketBits
	pngFlateHash3Mult   = uint32(0x1e35a7bd)
	pngFlateHash4Mult   = uint32(0x9e3779b1)
	pngFlateMinMatch    = 3
	pngFlateMaxMatch    = 258
)

// RFC 1951字面量、长度、距离、固定Huffman打包查表与常驻热压缩器池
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
	pngFlateLenSymTable        [256]uint8
	pngFlateDistCodeLo         [256]uint8
	pngFlateDistCodeHi         [256]uint8
	pngFlateFixedLitCodes      [288]uint16
	pngFlateFixedLitLens       [288]uint8
	pngFlateFixedDistCode      [30]uint16
	pngFlateFixedLitPack       [256]uint32
	pngFlateFixedLenPack256    [256]uint64
	pngFlateFixedShortDistPack [256]uint64
	pngFlateFixedDistPack      [30]uint64
	flateGlobalWriterPool      = flateWriterHotPool{maxHot: flateHotPoolDefaultMax()}
)

// flateWriterHotPool 对FlateWriter维护有界常驻热槽，防止GC频繁回收大状态结构，超出上限时平滑溢流至sync.Pool
type flateWriterHotPool struct {
	mu       sync.Mutex
	slots    []*FlateWriter
	maxHot   int
	overflow sync.Pool
}

// pngFlateBitWriter 使用64位累加器以LSB-first顺序高速写出DEFLATE比特流
type pngFlateBitWriter struct {
	dst   io.Writer
	bits  uint64
	nbits uint
	n     int
	buf   [pngFlateBitBufSize + 512]byte
	err   error
}

// pngFlateLZSeq 描述8字节紧凑零拷贝LZ77序列并预存距离符号索引
type pngFlateLZSeq struct {
	litLen   uint16
	matchLen uint8
	_        uint8
	dist     uint16
	distSym  uint8
	_        uint8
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

// pngFlateHuffScratch 复用动态Huffman块构建与序列写出打包表，消除热路径栈重建与堆分配
type pngFlateHuffScratch struct {
	active        [286]pngFlateSymFreq
	nodes         [286 * 2]pngFlateHuffNode
	depth         [286 * 2]uint16
	litLens       [286]uint8
	litCodes      [286]uint16
	distLens      [30]uint8
	distCodes     [30]uint16
	clFreq        [19]uint32
	clLens        [19]uint8
	clCodes       [19]uint16
	rleSym        [286 + 30]uint8
	rleExtra      [286 + 30]uint8
	litPack       [256]uint32
	lenPack256    [256]uint64
	shortDistPack [256]uint64
	distPack      [30]uint64
}

// init 预计算RFC 1951长度码、距离码、固定Huffman编码表与打包查找表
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
	for i := range 256 {
		pngFlateFixedLitPack[i] = uint32(pngFlateFixedLitCodes[i]) | uint32(pngFlateFixedLitLens[i])<<16
	}
	for c := range 28 {
		cl := uint64(pngFlateFixedLitLens[257+c])
		code := uint64(pngFlateFixedLitCodes[257+c])
		tot := (cl + uint64(pngFlateLenExtra[c])) << 32
		start := int(pngFlateLenBase[c]) - 3
		end := int(pngFlateLenBase[c+1]) - 3
		for i := start; i < end; i++ {
			pngFlateFixedLenPack256[i] = (code | (uint64(i-start) << cl)) | tot
		}
	}
	pngFlateFixedLenPack256[255] = uint64(pngFlateFixedLitCodes[285]) | (uint64(pngFlateFixedLitLens[285]) << 32)
	for i := range 30 {
		pngFlateFixedDistCode[i] = bits.Reverse16(uint16(i)) >> 11
		pngFlateFixedDistPack[i] = uint64(pngFlateFixedDistCode[i]) | 5<<16 | (5+uint64(pngFlateDistExtra[i]))<<24 | uint64(pngFlateDistBase[i]-1)<<32
	}
	for c := range 16 {
		code := uint64(pngFlateFixedDistCode[c])
		tot := (5 + uint64(pngFlateDistExtra[c])) << 32
		start := int(pngFlateDistBase[c]) - 1
		end := int(pngFlateDistBase[c+1]) - 1
		for d := start; d < end; d++ {
			pngFlateFixedShortDistPack[d] = (code | (uint64(d-start) << 5)) | tot
		}
	}
}

// flateHotPoolDefaultMax 按CPU核数计算FlateWriter常驻热池有界槽位数(2..4)
// 返回: int 常驻热槽位上限
func flateHotPoolDefaultMax() int {
	return min(max(runtime.GOMAXPROCS(0)/4, 2), 4)
}

// acquirePNGFlateWriter 从常驻热池借出并重置高速DEFLATE编码器
// 入参: w 目标输出流, level 压缩级别(0..9或-1默认)
// 返回: *FlateWriter 编码器实例
func acquirePNGFlateWriter(w io.Writer, level int) *FlateWriter {
	return AcquireFlateWriter(w, level)
}

// releasePNGFlateWriter 解绑输出流并归还DEFLATE编码器至常驻热池
// 入参: fw 编码器实例
func releasePNGFlateWriter(fw *FlateWriter) {
	ReleaseFlateWriter(fw)
}

// newPNGFlateWriter 创建指定压缩级别(0..9)的高速DEFLATE编码器
// 入参: w 目标输出流, level 压缩级别
// 返回: *FlateWriter 编码器实例
func newPNGFlateWriter(w io.Writer, level int) *FlateWriter {
	lvl := pngFlateClampLevel(level)
	fw := &FlateWriter{
		level:    lvl,
		canStore: true,
		seqs:     make([]pngFlateLZSeq, 0, pngFlateInitSeqCap),
		lits:     make([]byte, 0, pngFlateInitLitCap),
	}
	fw.ensureTables()
	fw.bw.reset(w)
	return fw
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

// pngFlateWriteSeqsPacked 使用256项长度与短距离直查表、短字面量融合写与汇编热循环高速写出全部LZ77序列与EOB
// 入参: bw 比特写入器, seqs 紧凑序列切片, lits 紧凑字面量切片, litPack 字面量打包表, lenPack 256项长度打包表, shortDistPack 256项短距离打包表, distPack 距离打包表, eobCode 块终结码字, eobLen 块终结码长, maxLitLen 字面量最大码长
func pngFlateWriteSeqsPacked(bw *pngFlateBitWriter, seqs []pngFlateLZSeq, lits []byte, litPack *[256]uint32, lenPack *[256]uint64, shortDistPack *[256]uint64, distPack *[30]uint64, eobCode uint16, eobLen, maxLitLen uint8) {
	acc := bw.bits
	nb := bw.nbits
	n := bw.n
	buf := bw.buf[:]
	_ = buf[pngFlateBitBufSize+511]
	if n >= pngFlateBitBufSize {
		bw.n = n
		bw.flushBuf()
		if bw.err != nil {
			return
		}
		n = bw.n
	}
	if nb >= 8 {
		binary.LittleEndian.PutUint64(buf[n:], acc)
		n += int(nb >> 3)
		acc >>= nb &^ 7
		nb &= 7
	}
	lpPos := 0
	nSeq := len(seqs)
	if nSeq > 0 {
		var litsPtr *byte
		if len(lits) > 0 {
			litsPtr = &lits[0]
		}
		st := flateWriteSeqsState{
			buf:           &buf[0],
			bufPos:        n,
			bufLim:        pngFlateBitBufSize,
			acc:           acc,
			nb:            uint64(nb),
			seqs:          &seqs[0],
			nSeq:          nSeq,
			seqIdx:        0,
			lits:          litsPtr,
			litPos:        0,
			litRem:        -1,
			litPack:       litPack,
			lenPack:       lenPack,
			shortDistPack: shortDistPack,
			distPack:      distPack,
		}
		if simdFlateWriteSeqs(&st) {
			for {
				if st.bufPos >= pngFlateBitBufSize {
					bw.n = st.bufPos
					bw.flushBuf()
					if bw.err != nil {
						return
					}
					st.bufPos = bw.n
				}
				if st.seqIdx >= st.nSeq {
					break
				}
				simdFlateWriteSeqs(&st)
			}
			acc = st.acc
			nb = uint(st.nb)
			n = st.bufPos
			lpPos = st.litPos
		} else {
			fast4 := maxLitLen <= 14
			for si := range nSeq {
				if n >= pngFlateBitBufSize {
					bw.n = n
					bw.flushBuf()
					if bw.err != nil {
						return
					}
					n = bw.n
				}
				s := seqs[si]
				ll := int(s.litLen)
				if ll > 3 {
					for ll > 3 {
						if n >= pngFlateBitBufSize {
							bw.n = n
							bw.flushBuf()
							if bw.err != nil {
								return
							}
							n = bw.n
						}
						chunk := ll
						if chunk > 192 {
							chunk = 192
						}
						lit := lits[lpPos : lpPos+chunk]
						_ = lit[chunk-1]
						lpPos += chunk
						ll -= chunk
						li := 0
						if fast4 {
							for ; li+4 <= chunk; li += 4 {
								p0 := litPack[lit[li]]
								p1 := litPack[lit[li+1]]
								p2 := litPack[lit[li+2]]
								p3 := litPack[lit[li+3]]
								acc |= uint64(uint16(p0)) << nb
								nb += uint(p0 >> 16)
								acc |= uint64(uint16(p1)) << nb
								nb += uint(p1 >> 16)
								acc |= uint64(uint16(p2)) << nb
								nb += uint(p2 >> 16)
								acc |= uint64(uint16(p3)) << nb
								nb += uint(p3 >> 16)
								binary.LittleEndian.PutUint64(buf[n:], acc)
								n += int(nb >> 3)
								acc >>= nb &^ 7
								nb &= 7
							}
						} else {
							for ; li+3 <= chunk; li += 3 {
								p0 := litPack[lit[li]]
								p1 := litPack[lit[li+1]]
								p2 := litPack[lit[li+2]]
								acc |= uint64(uint16(p0)) << nb
								nb += uint(p0 >> 16)
								acc |= uint64(uint16(p1)) << nb
								nb += uint(p1 >> 16)
								acc |= uint64(uint16(p2)) << nb
								nb += uint(p2 >> 16)
								binary.LittleEndian.PutUint64(buf[n:], acc)
								n += int(nb >> 3)
								acc >>= nb &^ 7
								nb &= 7
							}
						}
						if li < chunk {
							for ; li < chunk; li++ {
								p := litPack[lit[li]]
								acc |= uint64(uint16(p)) << nb
								nb += uint(p >> 16)
							}
							binary.LittleEndian.PutUint64(buf[n:], acc)
							n += int(nb >> 3)
							acc >>= nb &^ 7
							nb &= 7
						}
					}
					if n >= pngFlateBitBufSize {
						bw.n = n
						bw.flushBuf()
						if bw.err != nil {
							return
						}
						n = bw.n
					}
				}
				if ll > 0 {
					for range ll {
						p := litPack[lits[lpPos]]
						lpPos++
						acc |= uint64(uint16(p)) << nb
						nb += uint(p >> 16)
					}
				}
				lp := lenPack[s.matchLen]
				var dVal uint64
				var dBits uint
				if s.dist < 256 {
					sp := shortDistPack[s.dist]
					dVal = uint64(uint32(sp))
					dBits = uint(sp >> 32)
				} else {
					dp := distPack[s.distSym]
					dVal = uint64(uint16(dp)) | ((uint64(s.dist) - (dp >> 32)) << ((dp >> 16) & 0xFF))
					dBits = uint((dp >> 24) & 0xFF)
				}
				lBits := uint(lp >> 32)
				if nb+lBits+dBits > 63 {
					binary.LittleEndian.PutUint64(buf[n:], acc)
					n += int(nb >> 3)
					acc >>= nb &^ 7
					nb &= 7
				}
				acc |= uint64(uint32(lp)) << nb
				nb += lBits
				acc |= dVal << nb
				nb += dBits
				binary.LittleEndian.PutUint64(buf[n:], acc)
				n += int(nb >> 3)
				acc >>= nb &^ 7
				nb &= 7
			}
		}
	}
	fast4 := maxLitLen <= 14
	ll := len(lits) - lpPos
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
		if chunk > 192 {
			chunk = 192
		}
		lit := lits[lpPos : lpPos+chunk]
		_ = lit[chunk-1]
		lpPos += chunk
		ll -= chunk
		li := 0
		if fast4 {
			for ; li+4 <= chunk; li += 4 {
				p0 := litPack[lit[li]]
				p1 := litPack[lit[li+1]]
				p2 := litPack[lit[li+2]]
				p3 := litPack[lit[li+3]]
				acc |= uint64(uint16(p0)) << nb
				nb += uint(p0 >> 16)
				acc |= uint64(uint16(p1)) << nb
				nb += uint(p1 >> 16)
				acc |= uint64(uint16(p2)) << nb
				nb += uint(p2 >> 16)
				acc |= uint64(uint16(p3)) << nb
				nb += uint(p3 >> 16)
				binary.LittleEndian.PutUint64(buf[n:], acc)
				n += int(nb >> 3)
				acc >>= nb &^ 7
				nb &= 7
			}
		} else {
			for ; li+3 <= chunk; li += 3 {
				p0 := litPack[lit[li]]
				p1 := litPack[lit[li+1]]
				p2 := litPack[lit[li+2]]
				acc |= uint64(uint16(p0)) << nb
				nb += uint(p0 >> 16)
				acc |= uint64(uint16(p1)) << nb
				nb += uint(p1 >> 16)
				acc |= uint64(uint16(p2)) << nb
				nb += uint(p2 >> 16)
				binary.LittleEndian.PutUint64(buf[n:], acc)
				n += int(nb >> 3)
				acc >>= nb &^ 7
				nb &= 7
			}
		}
		if li < chunk {
			for ; li < chunk; li++ {
				p := litPack[lit[li]]
				acc |= uint64(uint16(p)) << nb
				nb += uint(p >> 16)
			}
			binary.LittleEndian.PutUint64(buf[n:], acc)
			n += int(nb >> 3)
			acc >>= nb &^ 7
			nb &= 7
		}
	}
	if n >= pngFlateBitBufSize {
		bw.n = n
		bw.flushBuf()
		if bw.err != nil {
			return
		}
		n = bw.n
	}
	acc |= uint64(eobCode) << nb
	nb += uint(eobLen)
	if nb >= 8 {
		binary.LittleEndian.PutUint64(buf[n:], acc)
		n += int(nb >> 3)
		acc >>= nb &^ 7
		nb &= 7
	}
	bw.bits = acc
	bw.nbits = nb
	bw.n = n
	if n >= pngFlateBitBufSize {
		bw.flushBuf()
	}
}

// pngFlateWriteStoredBlock 将原始字节切片以标准RFC 1951 Stored块格式写出
// 入参: bw 比特写入器, raw 原始字节切片, eof 是否终结块
func pngFlateWriteStoredBlock(bw *pngFlateBitWriter, raw []byte, eof bool) {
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
}

// pngFlateClampLevel 将压缩级别规范至[0..9]，负值映射为默认级别5
// 入参: level 原始压缩级别
// 返回: int 规范压缩级别
func pngFlateClampLevel(level int) int {
	if level < 0 {
		return 5
	}
	if level > 9 {
		return 9
	}
	return level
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

// pngFlateHashMode 返回压缩级别对应的哈希引擎模式(0=Store,1=Fast4B,2=Bucket4x4B+H3,3=Chain4B+H3)
// 入参: lvl 规范压缩级别
// 返回: int 哈希模式编号
func pngFlateHashMode(lvl int) int {
	if lvl == 0 {
		return 0
	}
	if lvl <= 3 {
		return 1
	}
	if lvl <= 5 {
		return 2
	}
	return 3
}

// pngFlateExtendMatch 优先通过AVX2 32B VPCMPEQB或NEON内核高速计算两段字节的最长公共前缀长度
// 入参: buf 窗口切片, a 历史起始索引, b 当前起始索引, maxLen 最大比较长度
// 返回: int 公共前缀长度
func pngFlateExtendMatch(buf []byte, a, b, maxLen int) int {
	if maxLen >= 32 && (simdHasAVX2 || simdHasNEON) {
		return simdFlateMatchLen(buf[a:], buf[b:], maxLen)
	}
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

// get 从有界常驻热槽或溢流sync.Pool借出FlateWriter，无可用实例时返回nil
// 返回: *FlateWriter 缓存的编码器实例
func (p *flateWriterHotPool) get() *FlateWriter {
	p.mu.Lock()
	if n := len(p.slots); n > 0 {
		fw := p.slots[n-1]
		p.slots[n-1] = nil
		p.slots = p.slots[:n-1]
		p.mu.Unlock()
		return fw
	}
	p.mu.Unlock()
	if v := p.overflow.Get(); v != nil {
		return v.(*FlateWriter)
	}
	return nil
}

// put 归还FlateWriter至有界常驻热槽，满载时平滑溢流至sync.Pool随GC回收
// 入参: fw 编码器实例
func (p *flateWriterHotPool) put(fw *FlateWriter) {
	if fw == nil {
		return
	}
	p.mu.Lock()
	if len(p.slots) < p.maxHot {
		p.slots = append(p.slots, fw)
		p.mu.Unlock()
		return
	}
	p.mu.Unlock()
	p.overflow.Put(fw)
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
	if m <= 24 {
		for i := 1; i < m; i++ {
			v := active[i]
			j := i - 1
			for j >= 0 && (active[j].freq > v.freq || (active[j].freq == v.freq && active[j].sym > v.sym)) {
				active[j+1] = active[j]
				j--
			}
			active[j+1] = v
		}
	} else {
		gaps := [6]int{132, 57, 23, 10, 4, 1}
		for _, g := range gaps {
			if g >= m {
				continue
			}
			for i := g; i < m; i++ {
				v := active[i]
				j := i - g
				for j >= 0 && (active[j].freq > v.freq || (active[j].freq == v.freq && active[j].sym > v.sym)) {
					active[j+g] = active[j]
					j -= g
				}
				active[j+g] = v
			}
		}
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

// writeDynamicBlock 使用256项长度直查表与无分支64-bit刷写写出动态Huffman块头、码长树及全部LZ77序列
// 入参: bw 比特写入器, seqs 压缩序列切片, lits 紧凑字面量切片, nLit 字面量表长, nDist 距离表长, nCL 码长表长, rleLen RLE条数, finalBit 终结块标记位
func (hs *pngFlateHuffScratch) writeDynamicBlock(bw *pngFlateBitWriter, seqs []pngFlateLZSeq, lits []byte, nLit, nDist, nCL, rleLen int, finalBit uint64) {
	pngFlateAssignCanonicalCodes(hs.litLens[:nLit], 15, hs.litCodes[:nLit])
	pngFlateAssignCanonicalCodes(hs.distLens[:nDist], 15, hs.distCodes[:nDist])
	pngFlateAssignCanonicalCodes(hs.clLens[:], 7, hs.clCodes[:])
	var maxLitLen uint8
	for i := range 256 {
		l := hs.litLens[i]
		if l > maxLitLen {
			maxLitLen = l
		}
		hs.litPack[i] = uint32(hs.litCodes[i]) | uint32(l)<<16
	}
	for c := range 28 {
		cl := uint64(hs.litLens[257+c])
		code := uint64(hs.litCodes[257+c])
		tot := (cl + uint64(pngFlateLenExtra[c])) << 32
		start := int(pngFlateLenBase[c]) - 3
		end := int(pngFlateLenBase[c+1]) - 3
		for i := start; i < end; i++ {
			hs.lenPack256[i] = (code | (uint64(i-start) << cl)) | tot
		}
	}
	hs.lenPack256[255] = uint64(hs.litCodes[285]) | (uint64(hs.litLens[285]) << 32)
	for i := range 30 {
		cl := uint64(hs.distLens[i])
		hs.distPack[i] = uint64(hs.distCodes[i]) | cl<<16 | (cl+uint64(pngFlateDistExtra[i]))<<24 | uint64(pngFlateDistBase[i]-1)<<32
	}
	for c := range 16 {
		cl := uint64(hs.distLens[c])
		code := uint64(hs.distCodes[c])
		tot := (cl + uint64(pngFlateDistExtra[c])) << 32
		start := int(pngFlateDistBase[c]) - 1
		end := int(pngFlateDistBase[c+1]) - 1
		for d := start; d < end; d++ {
			hs.shortDistPack[d] = (code | (uint64(d-start) << cl)) | tot
		}
	}
	if bw.n >= pngFlateBitBufSize {
		bw.flushBuf()
		if bw.err != nil {
			return
		}
	}
	acc := bw.bits
	nb := bw.nbits
	n := bw.n
	buf := bw.buf[:]
	_ = buf[pngFlateBitBufSize+511]
	hdr := (finalBit | (2 << 1)) | (uint64(nLit-257) << 3) | (uint64(nDist-1) << 8) | (uint64(nCL-4) << 13)
	acc |= hdr << nb
	nb += 17
	if nb >= 32 {
		binary.LittleEndian.PutUint32(buf[n:], uint32(acc))
		n += 4
		acc >>= 32
		nb -= 32
	}
	for i := range nCL {
		acc |= uint64(hs.clLens[pngFlateCLOrder[i]]) << nb
		nb += 3
		if nb >= 32 {
			binary.LittleEndian.PutUint32(buf[n:], uint32(acc))
			n += 4
			acc >>= 32
			nb -= 32
		}
	}
	rleSym := hs.rleSym[:rleLen]
	rleExtra := hs.rleExtra[:rleLen]
	for i := range rleLen {
		sym := rleSym[i]
		acc |= uint64(hs.clCodes[sym]) << nb
		nb += uint(hs.clLens[sym])
		if sym >= 16 {
			switch sym {
			case 16:
				acc |= uint64(rleExtra[i]) << nb
				nb += 2
			case 17:
				acc |= uint64(rleExtra[i]) << nb
				nb += 3
			default:
				acc |= uint64(rleExtra[i]) << nb
				nb += 7
			}
		}
		if nb >= 32 {
			binary.LittleEndian.PutUint32(buf[n:], uint32(acc))
			n += 4
			acc >>= 32
			nb -= 32
		}
	}
	bw.bits = acc
	bw.nbits = nb
	bw.n = n
	if n >= pngFlateBitBufSize {
		bw.flushBuf()
		if bw.err != nil {
			return
		}
	}
	pngFlateWriteSeqsPacked(bw, seqs, lits, &hs.litPack, &hs.lenPack256, &hs.shortDistPack, &hs.distPack, hs.litCodes[256], hs.litLens[256], maxLitLen)
}

// writeOptimalBlock 在Stored、Fixed与Dynamic三种RFC 1951块格式中精确择优并写出比特流，返回是否使用了Stored块
// 入参: bw 比特写入器, seqs 压缩序列切片, lits 紧凑字面量切片, rawStore 可选Stored回退原始字节(可nil), litFreq 字面量频次, distFreq 距离频次, eof 是否终结块
// 返回: bool 是否写出Stored块
func (hs *pngFlateHuffScratch) writeOptimalBlock(bw *pngFlateBitWriter, seqs []pngFlateLZSeq, lits, rawStore []byte, litFreq *[286]uint32, distFreq *[30]uint32, eof bool) bool {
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
	storedTotalBits := ^uint64(0)
	if len(rawStore) > 0 {
		numStored := max(1, (len(rawStore)+65534)/65535)
		padBits := (8 - ((bw.nbits + 3) & 7)) & 7
		storedTotalBits = 3 + uint64(padBits) + 32 + uint64(numStored-1)*40 + uint64(len(rawStore))*8
	}
	dynTotalBits := ^uint64(0)
	var nLit, nDist, nCL, rleLen int
	if len(lits)+len(seqs) > 8 {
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
	if len(rawStore) > 0 && storedTotalBits <= fixedTotalBits && storedTotalBits <= dynTotalBits {
		pngFlateWriteStoredBlock(bw, rawStore, eof)
		return true
	}
	if fixedTotalBits <= dynTotalBits {
		bw.writeBits(finalBit|(1<<1), 3)
		pngFlateWriteSeqsPacked(bw, seqs, lits, &pngFlateFixedLitPack, &pngFlateFixedLenPack256, &pngFlateFixedShortDistPack, &pngFlateFixedDistPack, pngFlateFixedLitCodes[256], pngFlateFixedLitLens[256], 9)
		return false
	}
	hs.writeDynamicBlock(bw, seqs, lits, nLit, nDist, nCL, rleLen, finalBit)
	return false
}

// ensureTables 按当前压缩级别按需分配3B哈希表与回溯链表，避免低压缩级别浪费L2缓存与堆内存
func (w *FlateWriter) ensureTables() {
	if w.level >= 4 && w.head3 == nil {
		w.head3 = new([pngFlateHash3Size]uint16)
	}
	if w.level >= 6 && w.prev == nil {
		w.prev = new([pngFlateWindowSize]uint16)
	}
}

// clearHashes 仅清空实际已写入过的紧凑16-bit哈希区间并归零延迟滑窗累计量，避免全表无谓清零
func (w *FlateWriter) clearHashes() {
	w.hashStaleShift = 0
	if w.hashUsed > 0 {
		clear(w.head[:w.hashUsed])
		w.hashUsed = 0
	}
	if w.head3Used && w.head3 != nil {
		clear(w.head3[:])
		w.head3Used = false
	}
}

// flushHashSlide 在真正读写哈希表前一次性合并执行累计延迟滑窗，全零行期间免除全部160KB哈希表扫描
func (w *FlateWriter) flushHashSlide() {
	shift := w.hashStaleShift
	if shift <= 0 {
		return
	}
	w.hashStaleShift = 0
	if shift >= pngFlateWinCap {
		w.clearHashes()
		return
	}
	if w.hashUsed > 0 {
		simdFlateSlideHash(w.head[:w.hashUsed], uint16(shift))
	}
	if w.head3Used && w.head3 != nil {
		simdFlateSlideHash(w.head3[:], uint16(shift))
	}
}

// markHashUsed 按当前压缩级别标记已使用的紧凑哈希区间供滑窗与重置精确处理
func (w *FlateWriter) markHashUsed() {
	if w.level <= 0 {
		return
	}
	if w.level >= 4 && w.level <= 5 {
		w.hashUsed = pngFlateBucketSlots
		w.head3Used = true
		return
	}
	if w.hashUsed < pngFlateHashSize {
		w.hashUsed = pngFlateHashSize
	}
	if w.level >= 6 {
		w.head3Used = true
	}
}

// setRowStride 设置PNG扫描行字节步距提示(含1字节滤镜头)以在查哈希前执行单条Uint64零哈希预探测
// 入参: stride 扫描行步距字节数
func (w *FlateWriter) setRowStride(stride int) {
	if stride > 0 && stride <= pngFlateWindowSize {
		w.rowStride = stride
		return
	}
	w.rowStride = 0
}

// setLevel 切换压缩级别、按需分配哈希表并在跨哈希模式边界时重置哈希状态
// 入参: level 新压缩级别(0..9或-1默认)
func (w *FlateWriter) setLevel(level int) {
	lvl := pngFlateClampLevel(level)
	if pngFlateHashMode(w.level) != pngFlateHashMode(lvl) {
		w.clearHashes()
		if w.filled > 0 {
			w.minCand = w.pos
		}
	}
	w.level = lvl
	w.ensureTables()
}

// reset 重置紧凑16-bit编码器至新输出流并仅清空已用哈希区间，保证100%跨复用逐字节确定性
// 入参: dst 新目标输出流
func (w *FlateWriter) reset(dst io.Writer) {
	w.bw.reset(dst)
	w.clearHashes()
	w.pos = 0
	w.filled = 0
	w.blockStart = 0
	w.pendingLit = 0
	w.minCand = 0
	w.rowStride = 0
	w.lastDist = 0
	w.winBase = 0
	w.seqs = w.seqs[:0]
	w.lits = w.lits[:0]
	clear(w.litFreq[:])
	clear(w.distFreq[:])
	w.miss = 0
	w.canStore = true
	w.usedStored = false
	w.closed = false
	w.ensureTables()
}

// presetWindow 在编码开始前使用前序数据末尾最多32KB预热滑动窗口与紧凑16-bit哈希表（不输出任何比特）
// 入参: dict 预热字典字节切片
func (w *FlateWriter) presetWindow(dict []byte) {
	if len(dict) == 0 || w.pos != 0 || w.filled != 0 {
		return
	}
	if len(dict) > pngFlateWindowSize {
		dict = dict[len(dict)-pngFlateWindowSize:]
	}
	n := len(dict)
	copy(w.win[:n], dict)
	w.pos = n
	w.filled = n
	w.blockStart = n
	w.minCand = 0
	w.canStore = true
	if w.level == 0 {
		return
	}
	w.ensureTables()
	w.markHashUsed()
	win := w.win[:n+8]
	winBase := w.winBase
	if w.level >= 6 {
		head := &w.head
		head3 := w.head3
		prev := w.prev
		lim := n - 4
		h3Start := max(0, n-pngFlateMaxD3)
		for i := 0; i <= lim; i++ {
			u := binary.LittleEndian.Uint32(win[i:])
			if u == 0 {
				j := i + 4
				for j+8 <= n && binary.LittleEndian.Uint64(win[j:]) == 0 {
					j += 8
				}
				for j < n && win[j] == 0 {
					j++
				}
				end4 := j - 4
				if end4 > i+1 {
					c0 := head[0]
					head[0] = uint16(i + 1)
					var d0 uint16
					if c0 != 0 {
						if diff := i - (int(c0) - 1); diff > 0 && diff <= pngFlateWindowSize {
							d0 = uint16(diff)
						}
					}
					prev[(winBase+uint32(i))&pngFlateWindowMask] = d0
					prev[(winBase+uint32(end4))&pngFlateWindowMask] = uint16(end4 - i)
					head[0] = uint16(end4 + 1)
					if end4 >= h3Start {
						head3[0] = uint16(end4 + 1)
					}
					i = end4
					continue
				}
			}
			cur16 := uint16(i + 1)
			h := (u * pngFlateHash4Mult) >> pngFlateHashShift
			cand16 := head[h]
			head[h] = cur16
			var delta uint16
			if cand16 != 0 {
				if diff := i - (int(cand16) - 1); diff > 0 && diff <= pngFlateWindowSize {
					delta = uint16(diff)
				}
			}
			prev[(winBase+uint32(i))&pngFlateWindowMask] = delta
			if i >= h3Start {
				head3[((u&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = cur16
			}
		}
		return
	}
	if w.level >= 4 {
		head := &w.head
		head3 := w.head3
		lim := n - 4
		h3Start := max(0, n-pngFlateMaxD3)
		for i := 0; i <= lim; i++ {
			u := binary.LittleEndian.Uint32(win[i:])
			if u == 0 {
				j := i + 4
				for j+8 <= n && binary.LittleEndian.Uint64(win[j:]) == 0 {
					j += 8
				}
				for j < n && win[j] == 0 {
					j++
				}
				end4 := j - 4
				if end4 > i+1 {
					cur16 := uint16(end4 + 1)
					head[3] = head[2]
					head[2] = head[1]
					head[1] = head[0]
					head[0] = cur16
					if end4 >= h3Start {
						head3[0] = cur16
					}
					i = end4
					continue
				}
			}
			cur16 := uint16(i + 1)
			base := ((u * pngFlateHash4Mult) >> pngFlateBucketShift) << 2
			head[base+3] = head[base+2]
			head[base+2] = head[base+1]
			head[base+1] = head[base]
			head[base] = cur16
			if i >= h3Start {
				head3[((u&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = cur16
			}
		}
		return
	}
	head := &w.head
	lim := n - 4
	for i := 0; i <= lim; i++ {
		h := (binary.LittleEndian.Uint32(win[i:]) * pngFlateHash4Mult) >> pngFlateHashShift
		head[h] = uint16(i + 1)
	}
}

// hasPendingBlock 判断当前块是否已累积待写出的序列或字面量字节
// 返回: bool 是否有未写出块数据
func (w *FlateWriter) hasPendingBlock() bool {
	if w.level == 0 {
		return w.pos > w.blockStart
	}
	return len(w.seqs) > 0 || len(w.lits) > 0
}

// needFlushBlock 判断当前块是否达到Token数、字面量字节上限或单序列字面量安全阈值需要刷出DEFLATE块
// 返回: bool 是否需要写出当前块
func (w *FlateWriter) needFlushBlock() bool {
	if w.level == 0 {
		return w.pos-w.blockStart >= pngFlateStoreMax
	}
	return len(w.seqs) >= pngFlateMaxSeqs-256 || len(w.lits) >= pngFlateMaxLits || w.pendingLit >= pngFlateMaxPendLit
}

// emitCurrentBlock 按Stored/Fixed/Dynamic自适应择优写出当前累积块，保留未压缩前瞻区
// 入参: eof 是否为最终块
// 返回: error 写入错误
func (w *FlateWriter) emitCurrentBlock(eof bool) error {
	if w.level == 0 {
		pngFlateWriteStoredBlock(&w.bw, w.win[w.blockStart:w.pos], eof)
		w.usedStored = true
		w.pos = 0
		w.filled = 0
		w.blockStart = 0
		w.pendingLit = 0
		w.canStore = true
		return w.bw.err
	}
	var rawStore []byte
	if w.canStore && w.pos > w.blockStart && w.pos-w.blockStart <= pngFlateStoreMax {
		rawStore = w.win[w.blockStart:w.pos]
	}
	if w.huff.writeOptimalBlock(&w.bw, w.seqs, w.lits, rawStore, &w.litFreq, &w.distFreq, eof) {
		w.usedStored = true
	}
	w.seqs = w.seqs[:0]
	w.lits = w.lits[:0]
	w.pendingLit = 0
	clear(w.litFreq[:])
	clear(w.distFreq[:])
	w.blockStart = w.pos
	w.canStore = true
	return w.bw.err
}

// maybeSlideWindow 当历史窗口超过32KB时滑移窗口并用SIMD饱和减法同步更新紧凑16-bit哈希偏移
func (w *FlateWriter) maybeSlideWindow() {
	if w.pos <= pngFlateWindowSize {
		return
	}
	if w.level == 0 && w.blockStart != w.pos {
		return
	}
	shift := w.pos - pngFlateWindowSize
	copy(w.win[:w.filled-shift], w.win[shift:w.filled])
	w.pos -= shift
	w.filled -= shift
	w.winBase += uint32(shift)
	if w.minCand > shift {
		w.minCand -= shift
	} else {
		w.minCand = 0
	}
	if w.canStore && w.blockStart >= shift {
		w.blockStart -= shift
	} else {
		w.canStore = false
		w.blockStart = 0
	}
	if w.hashUsed > 0 || w.head3Used {
		w.hashStaleShift += shift
	}
}

// ensureBlockCap 一次性确保seqs与lits底层切片容量足以容纳本次分段及RLE跨前瞻最坏产出，消除热循环扩容检查
// 入参: segLen 本次待压缩字节数
func (w *FlateWriter) ensureBlockCap(segLen int) {
	needSeqs := len(w.seqs) + (segLen+pngFlateRowAhead)/3 + 16
	if cap(w.seqs) < needSeqs {
		nc := max(needSeqs, cap(w.seqs)*2)
		ns := make([]pngFlateLZSeq, len(w.seqs), nc)
		copy(ns, w.seqs)
		w.seqs = ns
	}
	needLits := len(w.lits) + segLen + pngFlateRowAhead + 16
	if cap(w.lits) < needLits {
		nc := max(needLits, cap(w.lits)*2)
		nl := make([]byte, len(w.lits), nc)
		copy(nl, w.lits)
		w.lits = nl
	}
}

// compressRange 按压缩级别直接调度紧凑16-bit LZ77匹配引擎
// 入参: start 起始窗口索引, limitEnd 扫描终止索引, bufEnd 有效缓冲终止索引
func (w *FlateWriter) compressRange(start, limitEnd, bufEnd int) {
	if start >= limitEnd {
		return
	}
	if w.level == 0 {
		w.pendingLit += limitEnd - start
		w.pos = limitEnd
		return
	}
	w.ensureTables()
	w.flushHashSlide()
	w.markHashUsed()
	w.ensureBlockCap(limitEnd - start)
	if w.level >= 6 {
		w.compressChainSeg(start, limitEnd, bufEnd)
		return
	}
	if w.level >= 4 {
		w.compressBucket4Seg(start, limitEnd, bufEnd)
		return
	}
	w.compressFastSeg(start, limitEnd, bufEnd)
}

// drainLookahead 将保留在窗口尾部的前瞻字节全部安全分段压缩完毕以准备块同步或终结
func (w *FlateWriter) drainLookahead() {
	for w.pos < w.filled {
		if w.needFlushBlock() {
			if err := w.emitCurrentBlock(false); err != nil {
				return
			}
		}
		end := min(w.filled, w.pos+32768)
		w.compressRange(w.pos, end, w.filled)
	}
}

// compressPendingRows 将窗口内累积的多行未压缩数据保留满前瞻后批量压缩并按需刷块
// 返回: error 写入错误
func (w *FlateWriter) compressPendingRows() error {
	for w.filled-w.pos > pngFlateRowAhead {
		end := min(w.filled-pngFlateRowAhead, w.pos+32768)
		w.compressRange(w.pos, end, w.filled)
		if w.needFlushBlock() {
			if err := w.emitCurrentBlock(false); err != nil {
				return err
			}
		}
	}
	return w.bw.err
}

// reserveRow 在滑动窗口末尾预留n字节连续写区供PNG行滤波零拷贝直写，不可直写时返回nil
// 入参: n 单行滤波总字节数（含1字节滤镜头）
// 返回: []byte 窗口内直写切片或nil
func (w *FlateWriter) reserveRow(n int) []byte {
	if w.bw.err != nil || w.level == 0 || n <= 0 || n > pngFlateWinCap-pngFlateWindowSize-pngFlateRowAhead {
		return nil
	}
	if pngFlateWinCap-w.filled < n {
		if err := w.compressPendingRows(); err != nil {
			return nil
		}
		w.maybeSlideWindow()
		if pngFlateWinCap-w.filled < n {
			return nil
		}
	}
	return w.win[w.filled : w.filled+n]
}

// commitRow 提交经reserveRow直写进滑动窗口的n字节并按水位触发批量压缩与滑窗
// 入参: n 已直写字节数
// 返回: error 写入错误
func (w *FlateWriter) commitRow(n int) error {
	w.filled += n
	if w.filled-w.pos >= 16384+pngFlateRowAhead || pngFlateWinCap-w.filled <= pngFlateRowAhead {
		if err := w.compressPendingRows(); err != nil {
			return err
		}
		if pngFlateWinCap-w.filled <= pngFlateRowAhead {
			w.maybeSlideWindow()
		}
	}
	return w.bw.err
}

// writeRow 将单行已滤波PNG字节直接拷入滑动窗口并在累积达水位或余量不足时触发压缩，消除中间批缓冲二次拷贝
// 入参: row 已滤波扫描行切片
// 返回: error 写入错误
func (w *FlateWriter) writeRow(row []byte) error {
	if w.bw.err != nil {
		return w.bw.err
	}
	n := len(row)
	if n == 0 {
		return nil
	}
	if dst := w.reserveRow(n); dst != nil {
		copy(dst, row)
		return w.commitRow(n)
	}
	_, err := w.write(row)
	return err
}

// writeNoneRow 将单行FilterNone原始字节直接写入滑动窗口，省去滤镜头拼接与批缓冲拷贝
// 入参: src 原始扫描行字节切片（不含1字节滤镜头）
// 返回: error 写入错误
func (w *FlateWriter) writeNoneRow(src []byte) error {
	if w.bw.err != nil {
		return w.bw.err
	}
	n := len(src) + 1
	if dst := w.reserveRow(n); dst != nil {
		dst[0] = 0
		copy(dst[1:], src)
		return w.commitRow(n)
	}
	var hdr [1]byte
	if _, err := w.write(hdr[:]); err != nil {
		return err
	}
	_, err := w.write(src)
	return err
}

// write 压缩写入字节流并保留16B尾部前瞻消除批边界硬截断，按Token与字面量预算自适应择优写出标准DEFLATE大块
// 入参: p 待压缩字节切片
// 返回: int 已处理字节数, error 写入错误
func (w *FlateWriter) write(p []byte) (int, error) {
	if w.bw.err != nil {
		return 0, w.bw.err
	}
	total := len(p)
	for len(p) > 0 {
		if w.level == 0 {
			avail := pngFlateStoreMax - (w.filled - w.blockStart)
			if avail <= 0 {
				if err := w.emitCurrentBlock(false); err != nil {
					return total - len(p), err
				}
				avail = pngFlateStoreMax
			}
			n := min(len(p), avail)
			copy(w.win[w.filled:w.filled+n], p[:n])
			w.filled += n
			p = p[n:]
			w.pos = w.filled
			if w.pos-w.blockStart >= pngFlateStoreMax {
				if err := w.emitCurrentBlock(false); err != nil {
					return total - len(p), err
				}
			}
			continue
		}
		if w.needFlushBlock() {
			if err := w.emitCurrentBlock(false); err != nil {
				return total - len(p), err
			}
		}
		avail := pngFlateWinCap - w.filled
		if avail <= pngFlateLookahead {
			if w.filled-w.pos > pngFlateLookahead {
				end := min(w.filled-pngFlateLookahead, w.pos+32768)
				w.compressRange(w.pos, end, w.filled)
			}
			w.maybeSlideWindow()
			avail = pngFlateWinCap - w.filled
		}
		if avail > 32768 {
			avail = 32768
		}
		n := min(len(p), avail)
		copy(w.win[w.filled:w.filled+n], p[:n])
		w.filled += n
		p = p[n:]
		for w.filled-w.pos > pngFlateLookahead {
			end := min(w.filled-pngFlateLookahead, w.pos+32768)
			w.compressRange(w.pos, end, w.filled)
			if w.needFlushBlock() {
				if err := w.emitCurrentBlock(false); err != nil {
					return total - len(p), err
				}
			}
		}
		if pngFlateWinCap-w.filled <= pngFlateLookahead {
			w.maybeSlideWindow()
		}
	}
	return total, w.bw.err
}

// writeZeroUpRow 对相同相邻PNG扫描行高速写出[2,0...]标准匹配序列，保留跨行前瞻与连续零行整行回溯且不打断相邻非零行匹配
// 入参: rowLen 扫描行像素字节数（不含1字节滤镜类型头）
// 返回: error 写入错误
func (w *FlateWriter) writeZeroUpRow(rowLen int) error {
	if w.bw.err != nil {
		return w.bw.err
	}
	if rowLen < 16 || w.level == 0 {
		var small [17]byte
		small[0] = 2
		if rowLen < 16 {
			_, err := w.write(small[:rowLen+1])
			return err
		}
		if _, err := w.write(small[:1]); err != nil {
			return err
		}
		var zeros [1024]byte
		rem := rowLen
		for rem > 0 {
			c := min(rem, len(zeros))
			if _, err := w.write(zeros[:c]); err != nil {
				return err
			}
			rem -= c
		}
		return w.bw.err
	}
	if w.filled-w.pos > pngFlateRowAhead {
		if err := w.compressPendingRows(); err != nil {
			return err
		}
	}
	if w.needFlushBlock() {
		if err := w.emitCurrentBlock(false); err != nil {
			return err
		}
	}
	if pngFlateWinCap-w.filled < 4 {
		for w.filled-w.pos > pngFlateLookahead {
			end := min(w.filled-pngFlateLookahead, w.pos+32768)
			w.compressRange(w.pos, end, w.filled)
			if w.needFlushBlock() {
				if err := w.emitCurrentBlock(false); err != nil {
					return err
				}
			}
		}
		w.maybeSlideWindow()
	}
	rowStart := w.filled
	firstChunk := min(rowLen+1, pngFlateWinCap-w.filled)
	w.win[rowStart] = 2
	clear(w.win[rowStart+1 : rowStart+firstChunk])
	w.filled = rowStart + firstChunk
	for w.pos < rowStart {
		if w.needFlushBlock() {
			if err := w.emitCurrentBlock(false); err != nil {
				return err
			}
		}
		end := min(rowStart, w.pos+32768)
		w.compressRange(w.pos, end, w.filled)
	}
	remZeros := (rowLen + 1) - firstChunk
	if w.pos < w.filled {
		w.emitZeroRowSpan(rowStart, w.filled)
	}
	for remZeros > 0 {
		if w.needFlushBlock() {
			if err := w.emitCurrentBlock(false); err != nil {
				return err
			}
		}
		avail := pngFlateWinCap - w.filled
		if avail <= 0 {
			w.maybeSlideWindow()
			avail = pngFlateWinCap - w.filled
		}
		chunk := min(remZeros, avail)
		clear(w.win[w.filled : w.filled+chunk])
		w.filled += chunk
		remZeros -= chunk
		w.emitZeroRun(w.filled)
	}
	if w.needFlushBlock() {
		if err := w.emitCurrentBlock(false); err != nil {
			return err
		}
	}
	if pngFlateWinCap-w.filled <= pngFlateLookahead {
		w.maybeSlideWindow()
	}
	return w.bw.err
}

// emitZeroRowSpan 写出全零Up行首段并衔接dist=1零游程，零哈希表写入以配合延迟滑窗
// 入参: rowStart 行首在win中位置, endPos 本段结束位置
func (w *FlateWriter) emitZeroRowSpan(rowStart, endPos int) {
	if w.pos == rowStart {
		w.lits = append(w.lits, 2, 0)
		w.pendingLit += 2
		w.litFreq[2]++
		w.litFreq[0]++
		w.pos += 2
		w.miss = 0
	} else if w.pos == rowStart+1 {
		w.lits = append(w.lits, 0)
		w.pendingLit++
		w.litFreq[0]++
		w.pos++
		w.miss = 0
	}
	w.emitZeroRun(endPos)
}

// emitZeroRun 从当前w.pos到endPos连续全零区间以(dist=1,len<=258)高速发射序列
// 入参: endPos 本段零游程终止位置
func (w *FlateWriter) emitZeroRun(endPos int) {
	left := endPos - w.pos
	if left <= 0 {
		return
	}
	for left >= pngFlateMinMatch {
		ml := min(left, pngFlateMaxMatch)
		lc := pngFlateLenSymTable[ml-3]
		w.seqs = append(w.seqs, pngFlateLZSeq{litLen: uint16(w.pendingLit), matchLen: uint8(ml - 3), dist: 0, distSym: 0})
		w.pendingLit = 0
		w.litFreq[257+int(lc)]++
		w.distFreq[0]++
		w.pos += ml
		left -= ml
	}
	if left > 0 {
		for range left {
			w.lits = append(w.lits, 0)
		}
		w.pendingLit += left
		w.litFreq[0] += uint32(left)
		w.pos += left
	}
	w.lastDist = 1
	w.miss = 0
}

// flush 压缩完残留前瞻字节、写出当前块并追加RFC 1951字节对齐同步空Stored块以支持流式拼接
// 返回: error 写入错误
func (w *FlateWriter) flush() error {
	if w.bw.err != nil {
		return w.bw.err
	}
	w.drainLookahead()
	if w.hasPendingBlock() {
		if err := w.emitCurrentBlock(false); err != nil {
			return err
		}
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

// finishBlock 压缩完前瞻数据并写出当前DEFLATE块但不插入Z_SYNC_FLUSH同步空块，返回尾部未满字节残留比特供位流无缝拼接
// 入参: eof 是否为整段DEFLATE流的最终块
// 返回: byte 残留低位比特字节, uint 残留有效比特数(0..7), error 写入错误
func (w *FlateWriter) finishBlock(eof bool) (byte, uint, error) {
	if w.bw.err != nil {
		return 0, 0, w.bw.err
	}
	w.drainLookahead()
	if w.hasPendingBlock() {
		if err := w.emitCurrentBlock(eof); err != nil {
			return 0, 0, err
		}
	} else if eof {
		w.bw.writeBits(1|(1<<1), 3)
		w.bw.writeBits(uint64(pngFlateFixedLitCodes[256]), uint(pngFlateFixedLitLens[256]))
	}
	for w.bw.nbits >= 8 {
		w.bw.buf[w.bw.n] = byte(w.bw.bits)
		w.bw.n++
		w.bw.bits >>= 8
		w.bw.nbits -= 8
		if w.bw.n >= pngFlateBitBufSize {
			w.bw.flushBuf()
		}
	}
	w.bw.flushBuf()
	if w.bw.err != nil {
		return 0, 0, w.bw.err
	}
	tailByte := byte(w.bw.bits)
	tailBits := w.bw.nbits
	w.bw.bits = 0
	w.bw.nbits = 0
	if eof {
		w.closed = true
	}
	return tailByte, tailBits, nil
}

// close 压缩完残留前瞻字节、写出终结块(BFINAL=1)并刷出全部残留比特至底层输出流
// 返回: error 写入错误
func (w *FlateWriter) close() error {
	if w.closed {
		return w.bw.err
	}
	w.closed = true
	if w.bw.err != nil {
		return w.bw.err
	}
	w.drainLookahead()
	if w.hasPendingBlock() {
		if err := w.emitCurrentBlock(true); err != nil {
			return err
		}
	} else {
		w.bw.writeBits(1|(1<<1), 3)
		w.bw.writeBits(uint64(pngFlateFixedLitCodes[256]), uint(pngFlateFixedLitLens[256]))
	}
	return w.bw.flushAligned()
}

// compressFastSeg 执行Level 1..3 15-bit紧凑16位单表哈希、PNG行步距/最近距离零哈希预探测与全寄存器汇编LZ77压缩
// 入参: start 起始窗口索引, limitEnd 扫描终止索引, bufEnd 有效缓冲终止索引
func (w *FlateWriter) compressFastSeg(start, limitEnd, bufEnd int) {
	win := w.win[:bufEnd+8]
	limit := min(limitEnd-1, bufEnd-4)
	minCand := w.minCand
	skipShift := uint(6)
	maxMiss := uint32(128)
	shortMissStep := uint32(2)
	switch w.level {
	case 1:
		skipShift, maxMiss, shortMissStep = 4, 384, 8
	case 2:
		skipShift, maxMiss, shortMissStep = 5, 256, 4
	}
	seqsBuf := w.seqs[:cap(w.seqs)]
	litsBuf := w.lits[:cap(w.lits)]
	st := flateFastScanState{
		win:           &win[0],
		head:          &w.head[0],
		seqs:          &seqsBuf[0],
		lits:          &litsBuf[0],
		litFreq:       &w.litFreq[0],
		distFreq:      &w.distFreq[0],
		lenSym:        &pngFlateLenSymTable[0],
		distLo:        &pngFlateDistCodeLo[0],
		distHi:        &pngFlateDistCodeHi[0],
		pos:           start,
		limit:         limit,
		bufEnd:        bufEnd,
		minCand:       minCand,
		nextEmit:      start,
		nSeq:          len(w.seqs),
		nLit:          len(w.lits),
		pendingLit:    w.pendingLit,
		rowStride:     w.rowStride,
		lastDist:      w.lastDist,
		miss:          w.miss,
		skipShift:     uint32(skipShift),
		maxMiss:       maxMiss,
		shortMissStep: shortMissStep,
		level:         uint32(w.level),
	}
	if start <= limit && simdFlateFastScan(&st) {
		nSeq := st.nSeq
		nLit := st.nLit
		pendingLit := st.pendingLit
		nextEmit := st.nextEmit
		if nextEmit < limitEnd {
			seg := win[nextEmit:limitEnd]
			copy(litsBuf[nLit:], seg)
			nLit += len(seg)
			pngFlateAddLitFreq(&w.litFreq, seg)
			pendingLit += len(seg)
			nextEmit = limitEnd
		}
		w.seqs = seqsBuf[:nSeq]
		w.lits = litsBuf[:nLit]
		w.pendingLit = pendingLit
		w.pos = nextEmit
		w.lastDist = st.lastDist
		w.miss = st.miss
		return
	}
	pos := start
	head := &w.head
	litFreq := &w.litFreq
	distFreq := &w.distFreq
	nSeq := len(w.seqs)
	nLit := len(w.lits)
	pendingLit := w.pendingLit
	nextEmit := start
	rowStride := w.rowStride
	lastDist := w.lastDist
	miss := w.miss
	for pos <= limit {
		s := pos
		var dist int
		var cand int
		var matchDiff uint64
		var zeroML int
		found := false
		for s <= limit {
			cv := binary.LittleEndian.Uint64(win[s:])
			u4 := uint32(cv)
			if u4 == 0 && s > minCand && win[s-1] == 0 {
				maxRem := min(pngFlateMaxMatch, bufEnd-s)
				ml := 4
				for ml+8 <= maxRem && binary.LittleEndian.Uint64(win[s+ml:]) == 0 {
					ml += 8
				}
				for ml < maxRem && win[s+ml] == 0 {
					ml++
				}
				zeroML = ml
				dist = 1
				found = true
				break
			}
			if rowStride > 0 && miss < 32 {
				if c := s - rowStride; c >= minCand {
					diff := cv ^ binary.LittleEndian.Uint64(win[c:])
					if uint32(diff) == 0 && (rowStride <= 256 || uint8(diff>>32) == 0) {
						dist = rowStride
						cand = c
						matchDiff = diff
						found = true
						break
					}
				}
				if lastDist > 0 && lastDist != rowStride {
					if c := s - lastDist; c >= minCand {
						diff := cv ^ binary.LittleEndian.Uint64(win[c:])
						if uint32(diff) == 0 && (lastDist <= 256 || uint8(diff>>32) == 0) {
							dist = lastDist
							cand = c
							matchDiff = diff
							found = true
							break
						}
					}
				}
			}
			h := (u4 * pngFlateHash4Mult) >> pngFlateHashShift
			cand16 := head[h]
			head[h] = uint16(s + 1)
			if cand16 != 0 {
				c := int(cand16) - 1
				if c >= minCand {
					if d := s - c; d > 0 && d <= pngFlateWindowSize {
						diff := cv ^ binary.LittleEndian.Uint64(win[c:])
						if uint32(diff) == 0 && (d <= 256 || uint8(diff>>32) == 0) {
							dist = d
							cand = c
							matchDiff = diff
							found = true
							break
						}
					}
				}
			}
			step := int(1 + (miss >> skipShift))
			if miss < maxMiss {
				miss += uint32(step)
			}
			s += step
		}
		if !found {
			pos = min(s, limitEnd)
			break
		}
		if zeroML > 0 {
			if nextEmit < s {
				seg := win[nextEmit:s]
				copy(litsBuf[nLit:], seg)
				nLit += len(seg)
				pngFlateAddLitFreq(litFreq, seg)
				pendingLit += len(seg)
			}
			lc := pngFlateLenSymTable[zeroML-3]
			seqsBuf[nSeq] = pngFlateLZSeq{litLen: uint16(pendingLit), matchLen: uint8(zeroML - 3), dist: 0, distSym: 0}
			nSeq++
			pendingLit = 0
			litFreq[257+int(lc)]++
			distFreq[0]++
			lastDist = 1
			miss = 0
			nextEmit = s + zeroML
			pos = nextEmit
			continue
		}
		back := false
		for s > nextEmit && cand > minCand && win[s-1] == win[cand-1] {
			s--
			cand--
			back = true
		}
		if nextEmit < s {
			seg := win[nextEmit:s]
			copy(litsBuf[nLit:], seg)
			nLit += len(seg)
			pngFlateAddLitFreq(litFreq, seg)
			pendingLit += len(seg)
		}
		maxRem := min(pngFlateMaxMatch, bufEnd-s)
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
		if ml > maxRem {
			ml = maxRem
		}
		lc := pngFlateLenSymTable[ml-3]
		dc := pngFlateDistCode(uint32(dist))
		seqsBuf[nSeq] = pngFlateLZSeq{litLen: uint16(pendingLit), matchLen: uint8(ml - 3), dist: uint16(dist - 1), distSym: dc}
		nSeq++
		pendingLit = 0
		litFreq[257+int(lc)]++
		distFreq[dc]++
		lastDist = dist
		nextPos := s + ml
		if w.level == 3 && nextPos-2 <= limit && nextPos-2 > s {
			p2 := nextPos - 2
			head[(binary.LittleEndian.Uint32(win[p2:])*pngFlateHash4Mult)>>pngFlateHashShift] = uint16(p2 + 1)
		}
		if ml >= 7 {
			miss = 0
		} else if miss < maxMiss {
			miss += shortMissStep
		}
		nextEmit = nextPos
		pos = nextPos
	}
	if nextEmit < limitEnd {
		seg := win[nextEmit:limitEnd]
		copy(litsBuf[nLit:], seg)
		nLit += len(seg)
		pngFlateAddLitFreq(litFreq, seg)
		pendingLit += len(seg)
		nextEmit = limitEnd
	}
	w.seqs = seqsBuf[:nSeq]
	w.lits = litsBuf[:nLit]
	w.pendingLit = pendingLit
	w.pos = nextEmit
	w.lastDist = lastDist
	w.miss = miss
}

// compressBucket4Seg 执行Level 4..5 14-bit 4路紧凑16位桶、14-bit 3B表、PNG行步距零哈希预探测与全寄存器汇编LZ77压缩
// 入参: start 起始窗口索引, limitEnd 扫描终止索引, bufEnd 有效缓冲终止索引
func (w *FlateWriter) compressBucket4Seg(start, limitEnd, bufEnd int) {
	win := w.win[:bufEnd+8]
	_ = win[bufEnd+7]
	limit := min(limitEnd-1, bufEnd-4)
	minCand := w.minCand
	ways := 4
	lazyWays := 3
	maxLazy := 16
	niceLen := 64
	insertLimit := 24
	skipThresh := uint32(256)
	skipShift := uint(7)
	maxSkipStep := 2
	if w.level == 4 {
		ways, lazyWays, maxLazy, niceLen, insertLimit = 2, 1, 6, 28, 12
		skipThresh, skipShift, maxSkipStep = 128, 6, 2
	}
	seqsBuf := w.seqs[:cap(w.seqs)]
	litsBuf := w.lits[:cap(w.lits)]
	st := flateBucket4ScanState{
		win:         &win[0],
		head:        &w.head[0],
		head3:       &w.head3[0],
		seqs:        &seqsBuf[0],
		lits:        &litsBuf[0],
		litFreq:     &w.litFreq[0],
		distFreq:    &w.distFreq[0],
		lenSym:      &pngFlateLenSymTable[0],
		distLo:      &pngFlateDistCodeLo[0],
		distHi:      &pngFlateDistCodeHi[0],
		pos:         start,
		limit:       limit,
		bufEnd:      bufEnd,
		minCand:     minCand,
		nextEmit:    start,
		nSeq:        len(w.seqs),
		nLit:        len(w.lits),
		pendingLit:  w.pendingLit,
		rowStride:   w.rowStride,
		lastDist:    w.lastDist,
		miss:        w.miss,
		ways:        uint32(ways),
		lazyWays:    uint32(lazyWays),
		maxLazy:     uint32(maxLazy),
		niceLen:     uint32(niceLen),
		insertLimit: uint32(insertLimit),
		skipThresh:  skipThresh,
		skipShift:   uint32(skipShift),
		maxSkipStep: uint32(maxSkipStep),
	}
	if start <= limit && simdFlateBucket4Scan(&st) {
		nSeq := st.nSeq
		nLit := st.nLit
		pendingLit := st.pendingLit
		nextEmit := st.nextEmit
		if nextEmit < limitEnd {
			seg := win[nextEmit:limitEnd]
			copy(litsBuf[nLit:], seg)
			nLit += len(seg)
			pngFlateAddLitFreq(&w.litFreq, seg)
			pendingLit += len(seg)
			nextEmit = limitEnd
		}
		w.seqs = seqsBuf[:nSeq]
		w.lits = litsBuf[:nLit]
		w.pendingLit = pendingLit
		w.pos = nextEmit
		w.lastDist = st.lastDist
		w.miss = st.miss
		return
	}
	pos := start
	head := &w.head
	head3 := w.head3
	litFreq := &w.litFreq
	distFreq := &w.distFreq
	nSeq := len(w.seqs)
	nLit := len(w.lits)
	pendingLit := w.pendingLit
	nextEmit := start
	rowStride := w.rowStride
	lastDist := w.lastDist
	miss := w.miss
	for pos <= limit {
		cv := binary.LittleEndian.Uint64(win[pos:])
		u := uint32(cv)
		maxRem := min(pngFlateMaxMatch, bufEnd-pos)
		if ((u^(u>>8))&0x00FFFFFF) == 0 && pos > minCand && win[pos-1] == byte(u) {
			b0 := byte(u)
			rep8 := uint64(u) | uint64(u)<<32
			runMax := bufEnd - pos
			run := 4
			if cv == rep8 && runMax >= 8 {
				run = 8
				for run+8 <= runMax && binary.LittleEndian.Uint64(win[pos+run:]) == rep8 {
					run += 8
				}
			}
			for run < runMax && win[pos+run] == b0 {
				run++
			}
			if run >= 8 || run >= maxRem {
				if nextEmit < pos {
					seg := win[nextEmit:pos]
					copy(litsBuf[nLit:], seg)
					nLit += len(seg)
					pngFlateAddLitFreq(litFreq, seg)
					pendingLit += len(seg)
				}
				remRun := run
				for remRun >= pngFlateMinMatch && pos <= limit {
					ml := min(remRun, pngFlateMaxMatch)
					lc := pngFlateLenSymTable[ml-3]
					seqsBuf[nSeq] = pngFlateLZSeq{litLen: uint16(pendingLit), matchLen: uint8(ml - 3), dist: 0, distSym: 0}
					nSeq++
					pendingLit = 0
					litFreq[257+int(lc)]++
					distFreq[0]++
					pos += ml
					remRun -= ml
				}
				lastDist = 1
				miss = 0
				tailStart := max(nextEmit, pos-2)
				endIdx := min(pos, limit+1)
				for idx := tailStart; idx < endIdx; idx++ {
					u1 := binary.LittleEndian.Uint32(win[idx:])
					if u1 == u {
						continue
					}
					c16 := uint16(idx + 1)
					b1 := ((u1 * pngFlateHash4Mult) >> pngFlateBucketShift) << 2
					_ = head[b1+3]
					head[b1+3] = head[b1+2]
					head[b1+2] = head[b1+1]
					head[b1+1] = head[b1]
					head[b1] = c16
					head3[((u1&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = c16
				}
				nextEmit = pos
				continue
			}
		}
		bestLen := 3
		bestDist := 0
		skipHash := false
		if rowStride > 0 && miss < 32 {
			if cand := pos - rowStride; cand >= minCand {
				if diff := cv ^ binary.LittleEndian.Uint64(win[cand:]); uint32(diff) == 0 {
					var ml int
					if diff != 0 {
						ml = bits.TrailingZeros64(diff) >> 3
					} else {
						ml = 8 + pngFlateExtendMatch(win, cand+8, pos+8, maxRem-8)
					}
					if ml > maxRem {
						ml = maxRem
					}
					bestLen = ml
					bestDist = rowStride
					if bestLen >= niceLen || bestLen >= maxRem {
						skipHash = true
					}
				}
			}
			if !skipHash && lastDist > 0 && lastDist != rowStride {
				if cand := pos - lastDist; cand >= minCand {
					if diff := cv ^ binary.LittleEndian.Uint64(win[cand:]); uint32(diff) == 0 {
						var ml int
						if diff != 0 {
							ml = bits.TrailingZeros64(diff) >> 3
						} else {
							ml = 8 + pngFlateExtendMatch(win, cand+8, pos+8, maxRem-8)
						}
						if ml > maxRem {
							ml = maxRem
						}
						if ml > bestLen {
							bestLen = ml
							bestDist = lastDist
							if bestLen >= niceLen || bestLen >= maxRem {
								skipHash = true
							}
						}
					}
				}
			}
		}
		if !skipHash {
			cur16 := uint16(pos + 1)
			base := ((u * pngFlateHash4Mult) >> pngFlateBucketShift) << 2
			_ = head[base+3]
			c0 := head[base]
			c1 := head[base+1]
			c2 := head[base+2]
			c3 := head[base+3]
			head[base+3] = c2
			head[base+2] = c1
			head[base+1] = c0
			head[base] = cur16
			var endQuad uint32
			if bestDist != 0 {
				endQuad = binary.LittleEndian.Uint32(win[pos+bestLen-3:])
			}
			if c0 != 0 {
				rw := ways
				if miss >= 128 && rw > 2 {
					rw = 2
				}
				cands := [4]uint16{c0, c1, c2, c3}
				for k := range rw {
					c16 := cands[k]
					if c16 == 0 {
						break
					}
					cand := int(c16) - 1
					if cand < minCand {
						break
					}
					d := pos - cand
					if d <= 0 || d > pngFlateWindowSize {
						break
					}
					if bestDist != 0 && binary.LittleEndian.Uint32(win[cand+bestLen-3:]) != endQuad {
						continue
					}
					if diff := cv ^ binary.LittleEndian.Uint64(win[cand:]); uint32(diff) == 0 {
						var ml int
						if diff != 0 {
							ml = bits.TrailingZeros64(diff) >> 3
						} else if maxRem >= 16 {
							if d2 := binary.LittleEndian.Uint64(win[cand+8:]) ^ binary.LittleEndian.Uint64(win[pos+8:]); d2 != 0 {
								ml = 8 + bits.TrailingZeros64(d2)>>3
							} else {
								ml = 16 + pngFlateExtendMatch(win, cand+16, pos+16, maxRem-16)
							}
						} else {
							ml = 8 + pngFlateExtendMatch(win, cand+8, pos+8, maxRem-8)
						}
						if ml > maxRem {
							ml = maxRem
						}
						if ml > bestLen && (ml > 4 || d <= pngFlateMaxD3 || bestDist == 0) {
							bestLen = ml
							bestDist = d
							if bestLen >= niceLen || bestLen >= maxRem {
								break
							}
							endQuad = binary.LittleEndian.Uint32(win[pos+bestLen-3:])
						}
					}
				}
			}
			if bestDist == 0 {
				h3 := ((u & 0xFFFFFF) * pngFlateHash3Mult) >> pngFlateHash3Shift
				c3Val := head3[h3]
				head3[h3] = cur16
				if c3Val != 0 {
					cand3 := int(c3Val) - 1
					if cand3 >= minCand {
						if d3 := pos - cand3; d3 > 0 && d3 <= pngFlateWindowSize {
							if diff := cv ^ binary.LittleEndian.Uint64(win[cand3:]); diff&0xFFFFFF == 0 {
								if uint32(diff) != 0 {
									if d3 <= pngFlateMaxD3 {
										bestLen = 3
										bestDist = d3
									}
								} else {
									var ml int
									if diff != 0 {
										ml = bits.TrailingZeros64(diff) >> 3
									} else if maxRem >= 16 {
										if d2 := binary.LittleEndian.Uint64(win[cand3+8:]) ^ binary.LittleEndian.Uint64(win[pos+8:]); d2 != 0 {
											ml = 8 + bits.TrailingZeros64(d2)>>3
										} else {
											ml = 16 + pngFlateExtendMatch(win, cand3+16, pos+16, maxRem-16)
										}
									} else {
										ml = 8 + pngFlateExtendMatch(win, cand3+8, pos+8, maxRem-8)
									}
									if ml > maxRem {
										ml = maxRem
									}
									bestLen = ml
									bestDist = d3
								}
							}
						}
					}
				}
			} else if bestLen < 16 {
				head3[((u&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = cur16
			}
		}
		if bestDist > 0 {
			origPos := pos
			ml, dist := bestLen, bestDist
			cand := pos - dist
			for pos > nextEmit && cand > minCand && ml < pngFlateMaxMatch && win[pos-1] == win[cand-1] {
				pos--
				cand--
				ml++
			}
			kStart := 1
			if ml < maxLazy && pos+1 <= limit && lazyWays > 0 {
				p2 := pos + 1
				cv2 := binary.LittleEndian.Uint64(win[p2:])
				u2 := uint32(cv2)
				b2 := ((u2 * pngFlateHash4Mult) >> pngFlateBucketShift) << 2
				_ = head[b2+3]
				l0 := head[b2]
				l1 := head[b2+1]
				l2 := head[b2+2]
				if p2 > origPos {
					head[b2+3] = l2
					head[b2+2] = l1
					head[b2+1] = l0
					head[b2] = uint16(p2 + 1)
				}
				maxRem2 := min(pngFlateMaxMatch, bufEnd-p2)
				bestLen2 := ml
				bestDist2 := 0
				if bestLen2 < maxRem2 && l0 != 0 {
					endQuad2 := binary.LittleEndian.Uint32(win[p2+bestLen2-3:])
					lcands := [3]uint16{l0, l1, l2}
					lw := lazyWays
					if miss >= 128 {
						lw = 1
					}
					for k := range lw {
						c16 := lcands[k]
						if c16 == 0 {
							break
						}
						cnd := int(c16) - 1
						if cnd < minCand {
							break
						}
						d2 := p2 - cnd
						if d2 <= 0 {
							continue
						}
						if d2 > pngFlateWindowSize {
							break
						}
						if binary.LittleEndian.Uint32(win[cnd+bestLen2-3:]) != endQuad2 {
							continue
						}
						if diff := cv2 ^ binary.LittleEndian.Uint64(win[cnd:]); uint32(diff) == 0 {
							var m2 int
							if diff != 0 {
								m2 = bits.TrailingZeros64(diff) >> 3
							} else if maxRem2 >= 16 {
								if dx := binary.LittleEndian.Uint64(win[cnd+8:]) ^ binary.LittleEndian.Uint64(win[p2+8:]); dx != 0 {
									m2 = 8 + bits.TrailingZeros64(dx)>>3
								} else {
									m2 = 16 + pngFlateExtendMatch(win, cnd+16, p2+16, maxRem2-16)
								}
							} else {
								m2 = 8 + pngFlateExtendMatch(win, cnd+8, p2+8, maxRem2-8)
							}
							if m2 > maxRem2 {
								m2 = maxRem2
							}
							if m2 > bestLen2 {
								bestLen2 = m2
								bestDist2 = d2
								if bestLen2 >= niceLen || bestLen2 >= maxRem2 {
									break
								}
								endQuad2 = binary.LittleEndian.Uint32(win[p2+bestLen2-3:])
							}
						}
					}
				}
				if bestDist2 > 0 && (bestLen2 > ml+1 || (bestLen2 == ml+1 && (dist > 64 || bestDist2 <= 4096))) {
					pos++
					ml, dist = bestLen2, bestDist2
				} else {
					kStart = 2
				}
			}
			if nextEmit < pos {
				seg := win[nextEmit:pos]
				copy(litsBuf[nLit:], seg)
				nLit += len(seg)
				pngFlateAddLitFreq(litFreq, seg)
				pendingLit += len(seg)
			}
			lc := pngFlateLenSymTable[ml-3]
			dc := pngFlateDistCode(uint32(dist))
			seqsBuf[nSeq] = pngFlateLZSeq{litLen: uint16(pendingLit), matchLen: uint8(ml - 3), dist: uint16(dist - 1), distSym: dc}
			nSeq++
			pendingLit = 0
			litFreq[257+int(lc)]++
			distFreq[dc]++
			lastDist = dist
			endIdx := min(pos+ml, limit+1)
			insertStart := max(pos+kStart, origPos+1)
			if ml <= insertLimit && (dist > 1 || ml <= 4) {
				for idx := insertStart; idx < endIdx; idx++ {
					u1 := binary.LittleEndian.Uint32(win[idx:])
					c16 := uint16(idx + 1)
					b1 := ((u1 * pngFlateHash4Mult) >> pngFlateBucketShift) << 2
					_ = head[b1+3]
					head[b1+3] = head[b1+2]
					head[b1+2] = head[b1+1]
					head[b1+1] = head[b1]
					head[b1] = c16
				}
				if pos+ml-1 < endIdx {
					idx := endIdx - 1
					u1 := binary.LittleEndian.Uint32(win[idx:])
					head3[((u1&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = uint16(idx + 1)
				}
			} else {
				if dist > 1 && ml >= 24 {
					stride := max(4, ml>>3)
					for idx := insertStart + stride; idx < endIdx-2; idx += stride {
						u1 := binary.LittleEndian.Uint32(win[idx:])
						b1 := ((u1 * pngFlateHash4Mult) >> pngFlateBucketShift) << 2
						h0 := head[b1]
						if h0 == 0 || idx-(int(h0)-1) > 16384 {
							_ = head[b1+3]
							head[b1+3] = head[b1+2]
							head[b1+2] = head[b1+1]
							head[b1+1] = h0
							head[b1] = uint16(idx + 1)
						}
					}
				}
				if pos+ml-2 <= limit {
					for idx := max(insertStart, pos+ml-2); idx < endIdx; idx++ {
						u1 := binary.LittleEndian.Uint32(win[idx:])
						if dist == 1 && ((u1^(u1>>8))&0x00FFFFFF) == 0 {
							continue
						}
						c16 := uint16(idx + 1)
						b1 := ((u1 * pngFlateHash4Mult) >> pngFlateBucketShift) << 2
						_ = head[b1+3]
						head[b1+3] = head[b1+2]
						head[b1+2] = head[b1+1]
						head[b1+1] = head[b1]
						head[b1] = c16
						head3[((u1&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = c16
					}
				}
			}
			if ml >= 4 {
				miss = 0
			} else {
				miss >>= 1
			}
			pos += ml
			nextEmit = pos
			continue
		}
		if miss >= skipThresh {
			step := min(maxSkipStep, 1+int((miss-skipThresh)>>skipShift))
			if rem := limitEnd - pos; step > rem {
				step = rem
			}
			pos += step
			if miss < 512 {
				miss += uint32(step)
			}
			continue
		}
		pos++
		if miss < 512 {
			miss++
		}
	}
	if nextEmit < limitEnd {
		seg := win[nextEmit:limitEnd]
		copy(litsBuf[nLit:], seg)
		nLit += len(seg)
		pngFlateAddLitFreq(litFreq, seg)
		pendingLit += len(seg)
		nextEmit = limitEnd
	}
	w.seqs = seqsBuf[:nSeq]
	w.lits = litsBuf[:nLit]
	w.pendingLit = pendingLit
	w.pos = nextEmit
	w.lastDist = lastDist
	w.miss = miss
}

// compressChainSeg 执行Level 6..9双层紧凑16位哈希(15-bit 4B主链+14-bit 3B表)、PNG行步距预探测、全寄存器汇编与多步Lazy Match高速LZ77压缩
// 入参: start 起始窗口索引, limitEnd 扫描终止索引, bufEnd 有效缓冲终止索引
func (w *FlateWriter) compressChainSeg(start, limitEnd, bufEnd int) {
	win := w.win[:bufEnd+8]
	limit := min(limitEnd-1, bufEnd-4)
	winBase := w.winBase
	minCand := w.minCand
	rowStride := w.rowStride
	lastDist := w.lastDist
	maxChain := 32
	lazyChain := 16
	goodLen := 12
	maxLazy := 32
	niceLen := 128
	insertLimit := 64
	highEntropyThresh := uint32(256)
	switch w.level {
	case 7:
		maxChain, lazyChain, goodLen, maxLazy, niceLen, insertLimit = 64, 32, 16, 48, 160, 64
		highEntropyThresh = ^uint32(0)
	case 8:
		maxChain, lazyChain, goodLen, maxLazy, niceLen, insertLimit = 128, 64, 32, 64, 224, 128
		highEntropyThresh = ^uint32(0)
	case 9:
		maxChain, lazyChain, goodLen, maxLazy, niceLen, insertLimit = 256, 128, 32, 258, 258, 258
		highEntropyThresh = ^uint32(0)
	}
	seqsBuf := w.seqs[:cap(w.seqs)]
	litsBuf := w.lits[:cap(w.lits)]
	st := flateChainScanState{
		win:               &win[0],
		head:              &w.head[0],
		head3:             &w.head3[0],
		prev:              &w.prev[0],
		seqs:              &seqsBuf[0],
		lits:              &litsBuf[0],
		litFreq:           &w.litFreq[0],
		distFreq:          &w.distFreq[0],
		lenSym:            &pngFlateLenSymTable[0],
		distLo:            &pngFlateDistCodeLo[0],
		distHi:            &pngFlateDistCodeHi[0],
		pos:               start,
		limit:             limit,
		bufEnd:            bufEnd,
		minCand:           minCand,
		nextEmit:          start,
		nSeq:              len(w.seqs),
		nLit:              len(w.lits),
		pendingLit:        w.pendingLit,
		rowStride:         rowStride,
		lastDist:          lastDist,
		winBase:           winBase,
		miss:              w.miss,
		maxChain:          uint32(maxChain),
		lazyChain:         uint32(lazyChain),
		goodLen:           uint32(goodLen),
		maxLazy:           uint32(maxLazy),
		niceLen:           uint32(niceLen),
		insertLimit:       uint32(insertLimit),
		highEntropyThresh: highEntropyThresh,
	}
	if start <= limit && simdFlateChainScan(&st) {
		nSeq := st.nSeq
		nLit := st.nLit
		pendingLit := st.pendingLit
		nextEmit := st.nextEmit
		if nextEmit < limitEnd {
			seg := win[nextEmit:limitEnd]
			copy(litsBuf[nLit:], seg)
			nLit += len(seg)
			pngFlateAddLitFreq(&w.litFreq, seg)
			pendingLit += len(seg)
			nextEmit = limitEnd
		}
		w.seqs = seqsBuf[:nSeq]
		w.lits = litsBuf[:nLit]
		w.pendingLit = pendingLit
		w.pos = nextEmit
		w.lastDist = st.lastDist
		w.miss = st.miss
		return
	}
	pos := start
	head := &w.head
	head3 := w.head3
	prev := w.prev
	litFreq := &w.litFreq
	distFreq := &w.distFreq
	nSeq := len(w.seqs)
	nLit := len(w.lits)
	pendingLit := w.pendingLit
	nextEmit := start
	miss := w.miss
	for pos <= limit {
		cv := binary.LittleEndian.Uint64(win[pos:])
		u := uint32(cv)
		maxRem := min(pngFlateMaxMatch, bufEnd-pos)
		if u == 0 && pos > minCand && win[pos-1] == 0 {
			ml := 4
			for ml+8 <= maxRem && binary.LittleEndian.Uint64(win[pos+ml:]) == 0 {
				ml += 8
			}
			for ml < maxRem && win[pos+ml] == 0 {
				ml++
			}
			if ml >= 16 || ml >= maxRem {
				if nextEmit < pos {
					seg := win[nextEmit:pos]
					copy(litsBuf[nLit:], seg)
					nLit += len(seg)
					pngFlateAddLitFreq(litFreq, seg)
					pendingLit += len(seg)
				}
				lc := pngFlateLenSymTable[ml-3]
				seqsBuf[nSeq] = pngFlateLZSeq{litLen: uint16(pendingLit), matchLen: uint8(ml - 3), dist: 0, distSym: 0}
				nSeq++
				pendingLit = 0
				litFreq[257+int(lc)]++
				distFreq[0]++
				lastDist = 1
				miss = 0
				tailStart := max(pos, pos+ml-2)
				for idx := tailStart; idx < pos+ml && idx <= limit; idx++ {
					u1 := binary.LittleEndian.Uint32(win[idx:])
					if u1 == 0 {
						continue
					}
					c16 := uint16(idx + 1)
					h1 := (u1 * pngFlateHash4Mult) >> pngFlateHashShift
					p16 := head[h1]
					head[h1] = c16
					var d1 uint16
					if p16 != 0 {
						if pIdx := int(p16) - 1; pIdx >= minCand {
							if diff := idx - pIdx; diff > 0 && diff <= pngFlateWindowSize {
								d1 = uint16(diff)
							}
						}
					}
					prev[(winBase+uint32(idx))&pngFlateWindowMask] = d1
					head3[((u1&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = c16
				}
				pos += ml
				nextEmit = pos
				continue
			}
		}
		bestLen := 3
		bestDist := 0
		skipHash := false
		if rowStride > 0 && miss < 32 {
			if cand := pos - rowStride; cand >= minCand {
				if diff := cv ^ binary.LittleEndian.Uint64(win[cand:]); uint32(diff) == 0 {
					var ml int
					if diff != 0 {
						ml = bits.TrailingZeros64(diff) >> 3
					} else {
						ml = 8 + pngFlateExtendMatch(win, cand+8, pos+8, maxRem-8)
					}
					if ml > maxRem {
						ml = maxRem
					}
					bestLen = ml
					bestDist = rowStride
					if bestLen >= niceLen || bestLen >= maxRem {
						skipHash = true
					}
				}
			}
			if !skipHash && lastDist > 0 && lastDist != rowStride {
				if cand := pos - lastDist; cand >= minCand {
					if diff := cv ^ binary.LittleEndian.Uint64(win[cand:]); uint32(diff) == 0 {
						var ml int
						if diff != 0 {
							ml = bits.TrailingZeros64(diff) >> 3
						} else {
							ml = 8 + pngFlateExtendMatch(win, cand+8, pos+8, maxRem-8)
						}
						if ml > maxRem {
							ml = maxRem
						}
						if ml > bestLen {
							bestLen = ml
							bestDist = lastDist
							if bestLen >= niceLen || bestLen >= maxRem {
								skipHash = true
							}
						}
					}
				}
			}
		}
		cur16 := uint16(pos + 1)
		h4 := (u * pngFlateHash4Mult) >> pngFlateHashShift
		cand16 := head[h4]
		head[h4] = cur16
		var delta uint16
		candPos := -1
		if cand16 != 0 {
			candPos = int(cand16) - 1
			if candPos >= minCand {
				if diff := pos - candPos; diff > 0 && diff <= pngFlateWindowSize {
					delta = uint16(diff)
				}
			}
		}
		prev[(winBase+uint32(pos))&pngFlateWindowMask] = delta
		if !skipHash && delta != 0 {
			minCandPos := max(minCand, pos-pngFlateWindowSize)
			cl := maxChain
			if miss >= highEntropyThresh {
				cl = max(8, maxChain>>2)
			}
			endOff := 0
			endQuad := u
			if bestDist != 0 {
				endOff = bestLen - 3
				endQuad = binary.LittleEndian.Uint32(win[pos+endOff:])
			}
			for chain := 0; chain < cl && candPos >= minCandPos; chain++ {
				d := pos - candPos
				if binary.LittleEndian.Uint32(win[candPos+endOff:]) == endQuad {
					if diff := cv ^ binary.LittleEndian.Uint64(win[candPos:]); uint32(diff) == 0 {
						var ml int
						if diff != 0 {
							ml = bits.TrailingZeros64(diff) >> 3
						} else if maxRem >= 16 {
							if d2 := binary.LittleEndian.Uint64(win[candPos+8:]) ^ binary.LittleEndian.Uint64(win[pos+8:]); d2 != 0 {
								ml = 8 + bits.TrailingZeros64(d2)>>3
							} else {
								ml = 16 + pngFlateExtendMatch(win, candPos+16, pos+16, maxRem-16)
							}
						} else {
							ml = 8 + pngFlateExtendMatch(win, candPos+8, pos+8, maxRem-8)
						}
						if ml > maxRem {
							ml = maxRem
						}
						if ml > bestLen {
							bestLen = ml
							bestDist = d
							if bestLen >= niceLen || bestLen >= maxRem {
								break
							}
							if bestLen >= goodLen && cl > 4 {
								cl = max(cl>>1, chain+4)
							}
							endOff = bestLen - 3
							endQuad = binary.LittleEndian.Uint32(win[pos+endOff:])
						}
					}
				}
				step := int(prev[(winBase+uint32(candPos))&pngFlateWindowMask])
				if step == 0 {
					break
				}
				candPos -= step
			}
		}
		h3 := ((u & 0xFFFFFF) * pngFlateHash3Mult) >> pngFlateHash3Shift
		c3Val := head3[h3]
		head3[h3] = cur16
		if bestDist == 0 && c3Val != 0 {
			cand3 := int(c3Val) - 1
			if cand3 >= minCand {
				if d3 := pos - cand3; d3 > 0 && d3 <= pngFlateWindowSize {
					if diff := cv ^ binary.LittleEndian.Uint64(win[cand3:]); diff&0xFFFFFF == 0 {
						if uint32(diff) != 0 {
							if d3 <= pngFlateMaxD3 {
								bestLen = 3
								bestDist = d3
							}
						} else {
							var ml int
							if diff != 0 {
								ml = bits.TrailingZeros64(diff) >> 3
							} else if maxRem >= 16 {
								if d2 := binary.LittleEndian.Uint64(win[cand3+8:]) ^ binary.LittleEndian.Uint64(win[pos+8:]); d2 != 0 {
									ml = 8 + bits.TrailingZeros64(d2)>>3
								} else {
									ml = 16 + pngFlateExtendMatch(win, cand3+16, pos+16, maxRem-16)
								}
							} else {
								ml = 8 + pngFlateExtendMatch(win, cand3+8, pos+8, maxRem-8)
							}
							if ml > maxRem {
								ml = maxRem
							}
							bestLen = ml
							bestDist = d3
						}
					}
				}
			}
		}
		if bestDist > 0 {
			ml, dist := bestLen, bestDist
			curLazyChain := lazyChain
			if miss >= highEntropyThresh {
				curLazyChain = max(4, lazyChain>>2)
			}
			kStart := 1
			for ml < maxLazy && pos+1 <= limit {
				p2 := pos + 1
				cv2 := binary.LittleEndian.Uint64(win[p2:])
				u2 := uint32(cv2)
				cur162 := uint16(p2 + 1)
				head3[((u2&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = cur162
				h2 := (u2 * pngFlateHash4Mult) >> pngFlateHashShift
				c162 := head[h2]
				head[h2] = cur162
				var delta2 uint16
				cand2 := -1
				if c162 != 0 {
					cand2 = int(c162) - 1
					if cand2 >= minCand {
						if diff := p2 - cand2; diff > 0 && diff <= pngFlateWindowSize {
							delta2 = uint16(diff)
						}
					}
				}
				prev[(winBase+uint32(p2))&pngFlateWindowMask] = delta2
				maxRem2 := min(pngFlateMaxMatch, bufEnd-p2)
				bestLen2 := ml
				bestDist2 := 0
				if delta2 != 0 && bestLen2 < maxRem2 {
					minCand2 := max(minCand, p2-pngFlateWindowSize)
					cl2 := curLazyChain
					if bestLen2 >= goodLen && cl2 > 2 {
						cl2 >>= 1
					}
					endOff2 := bestLen2 - 3
					endQuad2 := binary.LittleEndian.Uint32(win[p2+endOff2:])
					for chain := 0; chain < cl2 && cand2 >= minCand2; chain++ {
						d2 := p2 - cand2
						if binary.LittleEndian.Uint32(win[cand2+endOff2:]) == endQuad2 {
							if diff := cv2 ^ binary.LittleEndian.Uint64(win[cand2:]); uint32(diff) == 0 {
								var m2 int
								if diff != 0 {
									m2 = bits.TrailingZeros64(diff) >> 3
								} else if maxRem2 >= 16 {
									if dx := binary.LittleEndian.Uint64(win[cand2+8:]) ^ binary.LittleEndian.Uint64(win[p2+8:]); dx != 0 {
										m2 = 8 + bits.TrailingZeros64(dx)>>3
									} else {
										m2 = 16 + pngFlateExtendMatch(win, cand2+16, p2+16, maxRem2-16)
									}
								} else {
									m2 = 8 + pngFlateExtendMatch(win, cand2+8, p2+8, maxRem2-8)
								}
								if m2 > maxRem2 {
									m2 = maxRem2
								}
								if m2 > bestLen2 {
									bestLen2 = m2
									bestDist2 = d2
									if bestLen2 >= niceLen || bestLen2 >= maxRem2 {
										break
									}
									endOff2 = bestLen2 - 3
									endQuad2 = binary.LittleEndian.Uint32(win[p2+endOff2:])
								}
							}
						}
						step := int(prev[(winBase+uint32(cand2))&pngFlateWindowMask])
						if step == 0 {
							break
						}
						cand2 -= step
					}
				}
				if bestDist2 > 0 && (bestLen2 > ml+1 || (bestLen2 == ml+1 && (dist > 64 || bestDist2 <= 4096))) {
					pos++
					ml, dist = bestLen2, bestDist2
					continue
				}
				kStart = 2
				break
			}
			if nextEmit < pos {
				seg := win[nextEmit:pos]
				copy(litsBuf[nLit:], seg)
				nLit += len(seg)
				pngFlateAddLitFreq(litFreq, seg)
				pendingLit += len(seg)
			}
			lc := pngFlateLenSymTable[ml-3]
			dc := pngFlateDistCode(uint32(dist))
			seqsBuf[nSeq] = pngFlateLZSeq{litLen: uint16(pendingLit), matchLen: uint8(ml - 3), dist: uint16(dist - 1), distSym: dc}
			nSeq++
			pendingLit = 0
			litFreq[257+int(lc)]++
			distFreq[dc]++
			lastDist = dist
			endIdx := min(pos+ml, limit+1)
			if ml <= insertLimit && (dist > 1 || ml <= 4) {
				for idx := pos + kStart; idx < endIdx; idx++ {
					u1 := binary.LittleEndian.Uint32(win[idx:])
					c16 := uint16(idx + 1)
					h1 := (u1 * pngFlateHash4Mult) >> pngFlateHashShift
					p16 := head[h1]
					head[h1] = c16
					var d1 uint16
					if p16 != 0 {
						if pIdx := int(p16) - 1; pIdx >= minCand {
							if diff := idx - pIdx; diff > 0 && diff <= pngFlateWindowSize {
								d1 = uint16(diff)
							}
						}
					}
					prev[(winBase+uint32(idx))&pngFlateWindowMask] = d1
					head3[((u1&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = c16
				}
			} else {
				tailStart := max(pos+kStart, pos+ml-3)
				if dist > 1 {
					stride := max(4, ml>>3)
					for idx := pos + kStart; idx < tailStart; idx += stride {
						u1 := binary.LittleEndian.Uint32(win[idx:])
						c16 := uint16(idx + 1)
						h1 := (u1 * pngFlateHash4Mult) >> pngFlateHashShift
						p16 := head[h1]
						head[h1] = c16
						var d1 uint16
						if p16 != 0 {
							if pIdx := int(p16) - 1; pIdx >= minCand {
								if diff := idx - pIdx; diff > 0 && diff <= pngFlateWindowSize {
									d1 = uint16(diff)
								}
							}
						}
						prev[(winBase+uint32(idx))&pngFlateWindowMask] = d1
					}
				}
				for idx := tailStart; idx < endIdx; idx++ {
					u1 := binary.LittleEndian.Uint32(win[idx:])
					if dist == 1 && u1 == 0 {
						continue
					}
					c16 := uint16(idx + 1)
					h1 := (u1 * pngFlateHash4Mult) >> pngFlateHashShift
					p16 := head[h1]
					head[h1] = c16
					var d1 uint16
					if p16 != 0 {
						if pIdx := int(p16) - 1; pIdx >= minCand {
							if diff := idx - pIdx; diff > 0 && diff <= pngFlateWindowSize {
								d1 = uint16(diff)
							}
						}
					}
					prev[(winBase+uint32(idx))&pngFlateWindowMask] = d1
					head3[((u1&0xFFFFFF)*pngFlateHash3Mult)>>pngFlateHash3Shift] = c16
				}
			}
			if ml >= 4 {
				miss = 0
			} else {
				miss >>= 1
			}
			pos += ml
			nextEmit = pos
			continue
		}
		pos++
		if miss < 512 {
			miss++
		}
	}
	if nextEmit < limitEnd {
		seg := win[nextEmit:limitEnd]
		copy(litsBuf[nLit:], seg)
		nLit += len(seg)
		pngFlateAddLitFreq(litFreq, seg)
		pendingLit += len(seg)
		nextEmit = limitEnd
	}
	w.seqs = seqsBuf[:nSeq]
	w.lits = litsBuf[:nLit]
	w.pendingLit = pendingLit
	w.pos = nextEmit
	w.lastDist = lastDist
	w.miss = miss
}
