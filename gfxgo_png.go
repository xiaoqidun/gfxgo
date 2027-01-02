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
	"bytes"
	"cmp"
	"context"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
)

// PNG编码常量定义（Adler-32模数、流式IDAT块尺寸与调色板哈希表尺寸）
const (
	pngAdlerMod             = 65521
	pngAdlerNMax            = 5552
	pngIDATBufSize          = 256 << 10
	pngEncoderMaxBufCap     = 512 << 10
	pngEncoderMaxHotOutCap  = 512 << 10
	pngEncoderMaxPoolOutCap = 4 << 20
	pngEncoderMaxRowCap     = 128 << 10
	pngEncoderMaxSlots      = 8
	pngPalHashSize          = 512
	pngPalHashMask          = pngPalHashSize - 1
	pngFilterNonePrev       = byte(0xFF)
	PNGNoCompression        = -2
)

// 标准RFC 2083 PNG色彩类型枚举
const (
	PNGColorAuto PNGColorType = iota
	PNGColorGray
	PNGColorRGB
	PNGColorIndexed
	PNGColorGrayAlpha
	PNGColorRGBA
)

// pngStripePool、pngIDATPool、pngScanSubsPool、pngSharedWarmPool与unpremulRecip分别按需懒池化条带状态、流式IDAT缓冲、并行子扫描器、边界预滤波共享窗口并预建精确反预乘倒数表
var (
	pngStripePool     sync.Pool
	pngIDATPool       sync.Pool
	pngScanSubsPool   sync.Pool
	pngSharedWarmPool sync.Pool
	pngSameSlabPool   sync.Pool
	pngPrevRowPool    sync.Pool
	pngProbeRowsPool  sync.Pool
	pngProbeChunkPool sync.Pool
	unpremulRecip     [256]uint32
)

// pngScanSubsBuf 封装可按核数弹性扩容的并行子扫描器切片
type pngScanSubsBuf struct {
	subs []pngStreamScanner
}

// pngSharedWarm 保存相邻压缩块边界一次预滤波得到的共享32KB窗口、末行打包像素、末行滤镜与Adler-32
type pngSharedWarm struct {
	refs       atomic.Int32
	filtered   []byte
	lastPacked []byte
	adler      uint32
	rows       int
	lastFilter byte
}

// pngProbeReleaseGroup 通过原子引用计数在全部探测分片编码完成后即时释放64KB分块Arena与行表
type pngProbeReleaseGroup struct {
	rem      atomic.Int32
	arena    pngProbeArena
	rowsBuf  *pngProbeRowsBuf
	sameSlab *pngSameSlabBuf
}

// pngChunkPart 表示投递给自适应DEFLATE压缩块协程的单段像素或探测行分片
type pngChunkPart struct {
	surf        *Surface
	surfRefs    *atomic.Int32
	yOff        int
	rows        int
	probeBand   pngProbeBand
	hasProbe    bool
	probeYOff   int
	probeColors *[256]pngPalEntry
	probeGroup  *pngProbeReleaseGroup
	outWarm     *pngSharedWarm
}

// pngProbeArena 通过64KB池化定长分块紧密存放全页1B/px流式探测唯一行索引，实现零浪费低RSS与近零堆分配
type pngProbeArena struct {
	chunks   []*[64 << 10]byte
	chunkArr [32]*[64 << 10]byte
	curChunk *[64 << 10]byte
	curOff   int
	used     int64
}

// pngProbeRowsBuf 封装池化唯一行切片索引表，供sync.Pool零逃逸复用
type pngProbeRowsBuf struct {
	rows [][]byte
}

// pngProbeBand 保存单条带1B/px流式无损探测的唯一行索引切片列表与相邻行相等标记
type pngProbeBand struct {
	height int
	same   []bool
	rows   [][]byte
}

// pngSameSlabBuf 封装池化相邻行相等标记切片，供sync.Pool按结构体指针零逃逸复用
type pngSameSlabBuf struct {
	data []bool
}

// pngPrevRowBuf 封装池化前一行像素暂存切片，供sync.Pool按结构体指针零逃逸复用
type pngPrevRowBuf struct {
	data []byte
}

// PNGColorType 定义流式PNG编码器的目标RFC 2083色彩类型，零值按Opaque与Gray自动推导
type PNGColorType uint8

// PNGPhys 定义标准RFC 2083 pHYs物理像素尺寸辅助块
type PNGPhys struct {
	PixelsPerUnitX uint32
	PixelsPerUnitY uint32
	Unit           byte
}

// PNGTextChunk 定义写入PNG文件的tEXt元数据块
type PNGTextChunk struct {
	Keyword string
	Text    string
}

// PNGEncoder 并发安全的可复用无损PNG编码器，仅保留有界小容量热槽且大缓冲自动退回GC回收
type PNGEncoder struct {
	mu    sync.Mutex
	slots []*pngStripeState
}

// pngStripeState 保存单个PNG条带编码所需的压缩器、扫描行、预设窗口、5路滤波器候选缓冲与位流拼接尾状态
type pngStripeState struct {
	fw         *FlateWriter
	buf        bytes.Buffer
	raw        []byte
	prev       []byte
	preset     []byte
	cand       [5][]byte
	tailByte   byte
	tailBits   uint
	usedStored bool
}

// pngBitStitcher 将多条带独立编码的RFC 1951比特流按精确比特偏移无Z_SYNC_FLUSH拼接写入目标流
type pngBitStitcher struct {
	dst io.Writer
	acc uint64
	nb  uint
	buf [pngFlateBitBufSize]byte
	n   int
}

// pngIDATWriter 以256KB按需懒初始化缓冲流式写出标准RFC 2083多IDAT数据块
type pngIDATWriter struct {
	dst io.Writer
	n   int
	buf []byte
}

// PNGEncodeOptions 定义无损并行PNG编码参数，CompressionLevel为零时默认采用级别5，PNGNoCompression表示无压缩Stored块极速无损，Workers非正时按核数自动切分条带
// KnownOpaque为true时提示源图全不透明以加速扫描判定，MaxProbeBytes为负时直接跳过全页调色板探测进入流式低内存编码
type PNGEncodeOptions struct {
	CompressionLevel int
	Workers          int
	TextChunks       []PNGTextChunk
	Encoder          *PNGEncoder
	KnownOpaque      bool
	MaxProbeBytes    int64
}

// PNGStreamOptions 配置流式无损PNG编码器的图像尺寸、色彩布局、位深、调色板、ICC/pHYs/DPI辅助块、压缩级别与元数据块
type PNGStreamOptions struct {
	Width            int
	Height           int
	Opaque           bool
	Gray             bool
	ColorType        PNGColorType
	BitDepth         int
	Palette          []color.NRGBA
	ICCP             []byte
	ICCPName         string
	Phys             *PNGPhys
	DPI              float64
	CompressionLevel int
	TextChunks       []PNGTextChunk
	Encoder          *PNGEncoder
}

// PNGStreamEncoder 支持按行或按水平条带流式编码标准RFC 2083无损PNG图像，无需整页像素缓冲与4B中转
type PNGStreamEncoder struct {
	dst           io.Writer
	enc           *PNGEncoder
	iw            *pngIDATWriter
	st            *pngStripeState
	width         int
	height        int
	writtenY      int
	colorType     byte
	bitDepth      byte
	bpp           int
	rowLen        int
	level         int
	adler         uint32
	hasPrev       bool
	hasPrevSrc    bool
	prevSrcPremul bool
	closed        bool
	err           error
	prevSrcRow    []byte
	prevFilter    byte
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

// pngPalEntry 保存调色板扫描阶段单个非预乘RGBA颜色及其出现频次
type pngPalEntry struct {
	color uint32
	freq  uint32
}

// pngStreamScanner 支持按条带增量无损探测透明性、Gray1/2/4/8与256色Indexed调色板，并在非灰度且色数>256时立即早退
type pngStreamScanner struct {
	premul      bool
	knownOpaque bool
	opaque      bool
	gray        bool
	gray1       bool
	gray2       bool
	gray4       bool
	tooMany     bool
	palCount    int
	lastRaw     uint32
	lastPair    uint64
	lastIdx     int
	hasLast     bool
	keys        [pngPalHashSize]uint32
	vals        [pngPalHashSize]uint16
	colors      [256]pngPalEntry
}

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

// isSolidPNGRow O(1)快速采样排除非纯色行后精确校验当前扫描行是否由单一像素重复构成
// 入参: cur 当前扫描行字节切片, bpp 每像素字节数
// 返回: bool 是否为纯色扫描行
func isSolidPNGRow(cur []byte, bpp int) bool {
	n := len(cur)
	if bpp <= 0 || n < bpp*2 {
		return false
	}
	b0 := cur[0]
	mid := ((n >> 1) / bpp) * bpp
	if cur[bpp] != b0 || cur[n-bpp] != b0 || cur[mid] != b0 {
		return false
	}
	if bpp >= 3 {
		b1, b2 := cur[1], cur[2]
		if cur[bpp+1] != b1 || cur[bpp+2] != b2 || cur[n-bpp+1] != b1 || cur[n-bpp+2] != b2 {
			return false
		}
	}
	return bytes.Equal(cur[bpp:], cur[:n-bpp])
}

// filterSolidPNGRowInto 对已判定为纯色的扫描行直接向dst输出全零None或单像素Sub滤波结果
// 入参: dst 长度为len(cur)+1的输出切片, cur 当前纯色行, bpp 每像素字节数
func filterSolidPNGRowInto(dst, cur []byte, bpp int) {
	allZero := true
	for i := range bpp {
		if cur[i] != 0 {
			allZero = false
			break
		}
	}
	if allZero {
		dst[0] = 0
		clear(dst[1:])
		return
	}
	dst[0] = 1
	copy(dst[1:1+bpp], cur[:bpp])
	clear(dst[1+bpp:])
}

// filterSolidPNGRow 对已判定为纯色的扫描行输出全零None或单像素Sub滤波结果
// 入参: cur 当前纯色行, bpp 每像素字节数, cand 候选缓冲数组
// 返回: []byte 带1字节滤镜头的滤波行切片
func filterSolidPNGRow(cur []byte, bpp int, cand *[5][]byte) []byte {
	n := len(cur)
	allZero := true
	for i := range bpp {
		if cur[i] != 0 {
			allZero = false
			break
		}
	}
	if allZero {
		outNone := cand[0][:n+1]
		outNone[0] = 0
		clear(outNone[1:])
		return outNone
	}
	outSub := cand[1][:n+1]
	outSub[0] = 1
	copy(outSub[1:1+bpp], cur[:bpp])
	clear(outSub[1+bpp:])
	return outSub
}

// pngFilterHysteresisLimit 仅对低熵结构化行(平均每字节残差<4)施加约1.56%温和滞后防抖动，中/高熵照片行零滞后严格按最小SAD选择
// 入参: sad 上一行延续滤波的SAD值, rowBytes 当前行原始字节数
// 返回: uint32 新候选滤波需严格低于该阈值才允许切换
func pngFilterHysteresisLimit(sad uint32, rowBytes int) uint32 {
	if sad <= 16 || sad >= uint32(rowBytes)<<2 {
		return sad
	}
	return sad - (sad >> 6)
}

// evalPNGFilter 按指定RFC 2083滤镜类型计算单行滤波结果与带提前剪枝的SAD（首行Avg调用SIMD内核）
// 入参: kind 滤镜类型(0..4), dst 长度为len(cur)+1的输出槽(kind=0不写入), cur 当前打包行, prev 上一打包行(首行为nil), bpp 每像素字节数, limit 剪枝阈值
// 返回: uint32 累计SAD
func evalPNGFilter(kind byte, dst, cur, prev []byte, bpp int, limit uint32) uint32 {
	n := len(cur)
	switch kind {
	case 0:
		return simdPNGRowNoneSAD(cur, limit)
	case 1:
		dst[0] = 1
		out := dst[1 : n+1]
		var sad uint32
		for i := range bpp {
			d := cur[i]
			out[i] = d
			sad += uint32(paethAbs(int32(int8(d))))
		}
		if sad < limit && n > bpp {
			sad += simdPNGFilterSubUpSAD(out[bpp:], cur[bpp:], cur[:n-bpp], limit-sad)
		}
		return sad
	case 2:
		dst[0] = 2
		return simdPNGFilterSubUpSAD(dst[1:n+1], cur, prev, limit)
	case 3:
		dst[0] = 3
		out := dst[1 : n+1]
		var sad uint32
		if prev == nil {
			for i := range bpp {
				d := cur[i]
				out[i] = d
				sad += uint32(paethAbs(int32(int8(d))))
			}
			if sad < limit && n > bpp {
				sad += simdPNGFilterAvgFirstSAD(out[bpp:], cur[bpp:], cur[:n-bpp], limit-sad)
			}
			return sad
		}
		for i := range bpp {
			d := cur[i] - (prev[i] >> 1)
			out[i] = d
			sad += uint32(paethAbs(int32(int8(d))))
		}
		if sad < limit && n > bpp {
			sad += simdPNGFilterAvgSAD(out[bpp:], cur[bpp:], cur[:n-bpp], prev[bpp:], limit-sad)
		}
		return sad
	default:
		dst[0] = 4
		out := dst[1 : n+1]
		var sad uint32
		for i := range bpp {
			d := cur[i] - prev[i]
			out[i] = d
			sad += uint32(paethAbs(int32(int8(d))))
		}
		if sad < limit && n > bpp {
			sad += simdPNGFilterPaethSAD(out[bpp:], cur[bpp:], cur[:n-bpp], prev[bpp:], prev[:n-bpp], limit-sad)
		}
		return sad
	}
}

// filterPNGRowIntoHyst 支持跨行滞后权重并将首选滤波直接算入dst，多数行零拷贝直出
// 入参: dst 长度为len(cur)+1的输出切片, cur 当前打包行, prev 上一打包行(首行为nil), bpp 每像素字节数, colorType 颜色类型, bitDepth 位深, level 压缩级别, cand 候选缓冲数组, prevFilter 可选跨行滤波状态指针
func filterPNGRowIntoHyst(dst, cur, prev []byte, bpp int, colorType, bitDepth byte, level int, cand *[5][]byte, prevFilter *byte) {
	n := len(cur)
	if colorType == 3 || bitDepth < 8 || level <= 1 {
		dst[0] = 0
		copy(dst[1:], cur)
		if prevFilter != nil {
			*prevFilter = 0
		}
		return
	}
	if isSolidPNGRow(cur, bpp) {
		filterSolidPNGRowInto(dst, cur, bpp)
		if prevFilter != nil {
			*prevFilter = dst[0]
		}
		return
	}
	earlyLow := uint32(n >> 5)
	if prev == nil {
		bestSAD := evalPNGFilter(0, dst, cur, nil, bpp, ^uint32(0))
		bestIdx := byte(0)
		if bestSAD > earlyLow {
			if s := evalPNGFilter(1, cand[1][:n+1], cur, nil, bpp, bestSAD); s < bestSAD {
				bestSAD = s
				bestIdx = 1
			}
			avgThresh := earlyLow
			if level <= 4 {
				avgThresh = uint32(n >> 2)
			}
			if bestSAD > avgThresh {
				if s := evalPNGFilter(3, cand[3][:n+1], cur, nil, bpp, bestSAD); s < bestSAD {
					bestIdx = 3
				}
			}
		}
		if bestIdx == 0 {
			dst[0] = 0
			copy(dst[1:], cur)
		} else {
			copy(dst, cand[bestIdx][:n+1])
		}
		if prevFilter != nil {
			*prevFilter = bestIdx
		}
		return
	}
	firstIdx := byte(2)
	useHyst := false
	if prevFilter != nil && *prevFilter <= 4 {
		firstIdx = *prevFilter
		useHyst = true
	}
	bestSAD := evalPNGFilter(firstIdx, dst, cur, prev, bpp, ^uint32(0))
	bestIdx := firstIdx
	if bestSAD <= earlyLow {
		if bestIdx == 0 {
			dst[0] = 0
			copy(dst[1:], cur)
		}
		if prevFilter != nil {
			*prevFilter = bestIdx
		}
		return
	}
	switchLimit := bestSAD
	if useHyst {
		switchLimit = pngFilterHysteresisLimit(bestSAD, n)
	}
	if firstIdx != 2 && switchLimit > 0 {
		if s := evalPNGFilter(2, cand[2][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
			bestSAD = s
			bestIdx = 2
			switchLimit = s
		}
	}
	if bestSAD > earlyLow && firstIdx != 0 && switchLimit > 0 {
		if s := simdPNGRowNoneSAD(cur, switchLimit); s < switchLimit {
			bestSAD = s
			bestIdx = 0
			switchLimit = s
		}
	}
	if bestSAD > earlyLow && firstIdx != 1 && switchLimit > 0 {
		if s := evalPNGFilter(1, cand[1][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
			bestSAD = s
			bestIdx = 1
			switchLimit = s
		}
	}
	if level <= 4 {
		if bestSAD > uint32(n>>2) {
			if firstIdx != 4 && switchLimit > 0 {
				if s := evalPNGFilter(4, cand[4][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
					bestSAD = s
					bestIdx = 4
					switchLimit = s
				}
			}
			if bestSAD > uint32(n>>1) && firstIdx != 3 && switchLimit > 0 {
				if s := evalPNGFilter(3, cand[3][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
					bestSAD = s
					bestIdx = 3
				}
			}
		}
	} else {
		if bestSAD > earlyLow && firstIdx != 3 && switchLimit > 0 {
			if s := evalPNGFilter(3, cand[3][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
				bestSAD = s
				bestIdx = 3
				switchLimit = s
			}
		}
		if bestSAD > 0 && firstIdx != 4 && switchLimit > 0 {
			if s := evalPNGFilter(4, cand[4][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
				bestIdx = 4
			}
		}
	}
	if bestIdx == 0 {
		dst[0] = 0
		copy(dst[1:], cur)
	} else if bestIdx != firstIdx {
		copy(dst, cand[bestIdx][:n+1])
	}
	if prevFilter != nil {
		*prevFilter = bestIdx
	}
}

// filterPNGRowCandHyst 支持跨行滞后权重并通过零拷贝轮换输出槽返回最佳滤波行切片
// 入参: cur 当前打包行, prev 上一打包行(首行为nil), bpp 每像素字节数, colorType 颜色类型, bitDepth 位深, level 压缩级别, cand 5路候选缓冲数组, prevFilter 可选跨行滤波状态指针
// 返回: []byte 带1字节滤镜头的最佳滤波行切片
func filterPNGRowCandHyst(cur, prev []byte, bpp int, colorType, bitDepth byte, level int, cand *[5][]byte, prevFilter *byte) []byte {
	n := len(cur)
	if colorType == 3 || bitDepth < 8 || level <= 1 {
		outNone := cand[0][:n+1]
		outNone[0] = 0
		copy(outNone[1:], cur)
		if prevFilter != nil {
			*prevFilter = 0
		}
		return outNone
	}
	if isSolidPNGRow(cur, bpp) {
		out := filterSolidPNGRow(cur, bpp, cand)
		if prevFilter != nil {
			*prevFilter = out[0]
		}
		return out
	}
	earlyLow := uint32(n >> 5)
	if prev == nil {
		bestSAD := evalPNGFilter(0, cand[0][:n+1], cur, nil, bpp, ^uint32(0))
		bestIdx := byte(0)
		if bestSAD > earlyLow {
			if s := evalPNGFilter(1, cand[1][:n+1], cur, nil, bpp, bestSAD); s < bestSAD {
				bestSAD = s
				bestIdx = 1
			}
			avgThresh := earlyLow
			if level <= 4 {
				avgThresh = uint32(n >> 2)
			}
			if bestSAD > avgThresh {
				if s := evalPNGFilter(3, cand[3][:n+1], cur, nil, bpp, bestSAD); s < bestSAD {
					bestIdx = 3
				}
			}
		}
		if prevFilter != nil {
			*prevFilter = bestIdx
		}
		if bestIdx == 0 {
			outNone := cand[0][:n+1]
			outNone[0] = 0
			copy(outNone[1:], cur)
			return outNone
		}
		return cand[bestIdx][:n+1]
	}
	firstIdx := byte(2)
	useHyst := false
	if prevFilter != nil && *prevFilter <= 4 {
		firstIdx = *prevFilter
		useHyst = true
	}
	bestSAD := evalPNGFilter(firstIdx, cand[firstIdx][:n+1], cur, prev, bpp, ^uint32(0))
	bestIdx := firstIdx
	if bestSAD <= earlyLow {
		if prevFilter != nil {
			*prevFilter = bestIdx
		}
		if bestIdx == 0 {
			outNone := cand[0][:n+1]
			outNone[0] = 0
			copy(outNone[1:], cur)
			return outNone
		}
		return cand[bestIdx][:n+1]
	}
	switchLimit := bestSAD
	if useHyst {
		switchLimit = pngFilterHysteresisLimit(bestSAD, n)
	}
	if firstIdx != 2 && switchLimit > 0 {
		if s := evalPNGFilter(2, cand[2][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
			bestSAD = s
			bestIdx = 2
			switchLimit = s
		}
	}
	if bestSAD > earlyLow && firstIdx != 0 && switchLimit > 0 {
		if s := simdPNGRowNoneSAD(cur, switchLimit); s < switchLimit {
			bestSAD = s
			bestIdx = 0
			switchLimit = s
		}
	}
	if bestSAD > earlyLow && firstIdx != 1 && switchLimit > 0 {
		if s := evalPNGFilter(1, cand[1][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
			bestSAD = s
			bestIdx = 1
			switchLimit = s
		}
	}
	if level <= 4 {
		if bestSAD > uint32(n>>2) {
			if firstIdx != 4 && switchLimit > 0 {
				if s := evalPNGFilter(4, cand[4][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
					bestSAD = s
					bestIdx = 4
					switchLimit = s
				}
			}
			if bestSAD > uint32(n>>1) && firstIdx != 3 && switchLimit > 0 {
				if s := evalPNGFilter(3, cand[3][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
					bestSAD = s
					bestIdx = 3
				}
			}
		}
	} else {
		if bestSAD > earlyLow && firstIdx != 3 && switchLimit > 0 {
			if s := evalPNGFilter(3, cand[3][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
				bestSAD = s
				bestIdx = 3
				switchLimit = s
			}
		}
		if bestSAD > 0 && firstIdx != 4 && switchLimit > 0 {
			if s := evalPNGFilter(4, cand[4][:n+1], cur, prev, bpp, switchLimit); s < switchLimit {
				bestIdx = 4
			}
		}
	}
	if prevFilter != nil {
		*prevFilter = bestIdx
	}
	if bestIdx == 0 {
		outNone := cand[0][:n+1]
		outNone[0] = 0
		copy(outNone[1:], cur)
		return outNone
	}
	return cand[bestIdx][:n+1]
}

// filterPNGRowInto 将最佳PNG滤波结果直接写入dst，None、纯色与首选滤波零中转直写，Level2..4与Level5..9分别与filterPNGRowFast和filterPNGRowBest逐字节一致
// 入参: dst 长度为len(cur)+1的窗口直写切片, cur 当前打包行, prev 上一打包行（首行为nil）, bpp 每像素字节数, colorType 颜色类型, bitDepth 位深, level 压缩级别, cand 候选缓冲数组
func filterPNGRowInto(dst, cur, prev []byte, bpp int, colorType, bitDepth byte, level int, cand *[5][]byte) {
	filterPNGRowIntoHyst(dst, cur, prev, bpp, colorType, bitDepth, level, cand, nil)
}

// filterAndWritePNGRow 优先将PNG滤波行零拷贝直写进FlateWriter滑动窗口，支持跨行滞后权重并同步增量更新Adler-32
// 入参: fw 压缩器实例, adler 当前校验和, cur 当前打包行, prev 上一打包行（首行为nil）, cand 候选缓冲数组, bpp 每像素字节数, colorType 颜色类型, bitDepth 位深, level 压缩级别, prevFilter 跨行滤波状态指针
// 返回: uint32 更新后校验和, error 写入错误
func filterAndWritePNGRow(fw *FlateWriter, adler uint32, cur, prev []byte, cand *[5][]byte, bpp int, colorType, bitDepth byte, level int, prevFilter *byte) (uint32, error) {
	rowTotal := len(cur) + 1
	if dst := fw.reserveRow(rowTotal); dst != nil {
		filterPNGRowIntoHyst(dst, cur, prev, bpp, colorType, bitDepth, level, cand, prevFilter)
		adler = pngAdler32Update(adler, dst)
		return adler, fw.commitRow(rowTotal)
	}
	filtered := filterPNGRowCandHyst(cur, prev, bpp, colorType, bitDepth, level, cand, prevFilter)
	adler = pngAdler32Update(adler, filtered)
	return adler, fw.writeRow(filtered)
}

// filterPNGRowFast 面向Level1..4执行SIMD行滤波并与filterPNGRowInto逐字节一致
// 入参: cur 当前打包行, prev 上一打包行（首行为nil）, cand 候选缓冲数组, bpp 每像素字节数, colorType 颜色类型, bitDepth 位深, level 压缩级别
// 返回: []byte 带1字节滤镜头的最佳滤波行切片
func filterPNGRowFast(cur, prev []byte, cand *[5][]byte, bpp int, colorType, bitDepth byte, level int) []byte {
	return filterPNGRowCandHyst(cur, prev, bpp, colorType, bitDepth, level, cand, nil)
}

// pngAdler32UpdateNoneRow 零拷贝增量更新[0, row...] FilterNone滤波行的Adler-32校验和
// 入参: adler 当前校验和, row 不含滤镜头的原始扫描行切片
// 返回: uint32 更新后校验和
func pngAdler32UpdateNoneRow(adler uint32, row []byte) uint32 {
	s1 := adler & 0xffff
	s2 := (adler>>16 + s1) % pngAdlerMod
	return simdAdler32Update(s2<<16|s1, row)
}

// NewPNGStreamEncoder 创建支持全色彩类型、位深、辅助块与直接紧凑行写入的无损流式PNG编码器
// 入参: w 目标输出流, opts 流式编码配置
// 返回: *PNGStreamEncoder 流式编码器, error 参数或写入错误
func NewPNGStreamEncoder(w io.Writer, opts PNGStreamOptions) (*PNGStreamEncoder, error) {
	if w == nil || opts.Width <= 0 || opts.Height <= 0 || uint64(opts.Width) > math.MaxUint32 || uint64(opts.Height) > math.MaxUint32 {
		return nil, ErrInvalid
	}
	colorType, bitDepth, bpp, rowLen, ok := resolvePNGStreamFormat(opts)
	if !ok {
		return nil, ErrInvalid
	}
	iccpName := opts.ICCPName
	if len(opts.ICCP) > 0 {
		if iccpName == "" {
			iccpName = "ICC"
		} else if !validPNGKeyword(iccpName) {
			return nil, ErrInvalid
		}
	}
	if err := validatePNGTextChunks(opts.TextChunks); err != nil {
		return nil, err
	}
	level := normalizePNGLevel(opts.CompressionLevel)
	if err := writePNGSignatureAndIHDR(w, opts.Width, opts.Height, bitDepth, colorType, nil); err != nil {
		return nil, err
	}
	if len(opts.ICCP) > 0 {
		if err := writePNGICCPChunk(w, iccpName, opts.ICCP, level); err != nil {
			return nil, err
		}
	}
	if err := writePNGPhysChunk(w, opts.Phys, opts.DPI); err != nil {
		return nil, err
	}
	if colorType == 3 {
		if err := writePNGPaletteChunks(w, opts.Palette); err != nil {
			return nil, err
		}
	}
	if len(opts.TextChunks) > 0 {
		if err := writePNGTextChunks(w, opts.TextChunks); err != nil {
			return nil, err
		}
	}
	iw := acquirePNGIDATWriter(w)
	zlibHdr := pngZlibHeader(level)
	if _, err := iw.Write(zlibHdr[:]); err != nil {
		releasePNGIDATWriter(iw)
		return nil, err
	}
	st := opts.Encoder.acquire(level, iw)
	st.ensureWorkBuffers(rowLen, level, true)
	st.fw.setRowStride(rowLen + 1)
	return &PNGStreamEncoder{
		dst:        w,
		enc:        opts.Encoder,
		iw:         iw,
		st:         st,
		width:      opts.Width,
		height:     opts.Height,
		colorType:  colorType,
		bitDepth:   bitDepth,
		bpp:        bpp,
		rowLen:     rowLen,
		level:      level,
		adler:      1,
		prevFilter: pngFilterNonePrev,
	}, nil
}

// UnfilterPNGRow 按RFC 2083第6节对单行PNG滤波数据执行原地无损逆滤波还原（prev为nil表示首行）
// 入参: filter 滤镜类型(0=None,1=Sub,2=Up,3=Average,4=Paeth), cur 当前行切片(原地还原), prev 上一行原始像素切片(首行可为nil), bpp 每像素字节数
func UnfilterPNGRow(filter byte, cur, prev []byte, bpp int) {
	n := len(cur)
	if n == 0 || bpp <= 0 {
		return
	}
	switch filter {
	case 0:
		return
	case 1:
		if n <= bpp {
			return
		}
		simdPNGUnfilterSub(cur, bpp)
	case 2:
		if len(prev) == 0 {
			return
		}
		m := min(n, len(prev))
		simdPNGUnfilterUp(cur[:m], prev[:m])
	case 3:
		if len(prev) == 0 {
			for i := bpp; i < n; i++ {
				cur[i] += cur[i-bpp] >> 1
			}
			return
		}
		if len(prev) >= n {
			simdPNGUnfilterAvg(cur, prev[:n], bpp)
			return
		}
		simdPNGUnfilterAvg(cur[:len(prev)], prev, bpp)
		for i := max(len(prev), bpp); i < n; i++ {
			cur[i] += cur[i-bpp] >> 1
		}
	case 4:
		if len(prev) == 0 {
			if n > bpp {
				simdPNGUnfilterSub(cur, bpp)
			}
			return
		}
		if len(prev) >= n {
			simdPNGUnfilterPaeth(cur, prev[:n], bpp)
			return
		}
		simdPNGUnfilterPaeth(cur[:len(prev)], prev, bpp)
		for i := len(prev); i < n; i++ {
			var a, c byte
			if i >= bpp {
				a = cur[i-bpp]
				if i-bpp < len(prev) {
					c = prev[i-bpp]
				}
			}
			cur[i] += paethPredictorBranchless(a, 0, c)
		}
	}
}

// EncodePNG 按标准RFC 1950/1951/2083无损编码PNG图像
// 入参: w 输出流, img 源图像, opts 编码选项
// 返回: error 编码或写入错误
func EncodePNG(w io.Writer, img image.Image, opts PNGEncodeOptions) error {
	return EncodePNGContext(context.Background(), w, img, opts)
}

// EncodePNGContext 按标准RFC 1950/1951/2083无损编码PNG图像并响应Context取消
// 自动执行单遍透明/灰阶低位深(1/2/4/8)/256色调色板无损分析，多核分带启用32KB Preset Window预热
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
	var grayRepack bool
	var packed1Bit bool
	var packed1BitInv bool
	var scan pngScanResult
	var sameSlab *pngSameSlabBuf
	var sameRows []bool
	var sameValid bool
	defer func() {
		releasePNGSameSlab(sameSlab)
	}()
	scanWorkers := opts.Workers
	if scanWorkers <= 0 {
		scanWorkers = runtime.GOMAXPROCS(0)
	}
	switch src := img.(type) {
	case *image.RGBA:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width*4, height) {
			return ErrInvalid
		}
		pix = src.Pix[off:]
		stride = src.Stride
		premul = true
		if opts.MaxProbeBytes < 0 {
			scan = scanPNGOpaqueOnly(pix, width, height, stride, opts.KnownOpaque)
		} else {
			if height > 1 {
				sameSlab = acquirePNGSameSlab(height)
				sameRows = sameSlab.data
			}
			scan, sameValid = scanPNGImageInfo(pix, width, height, stride, true, opts.KnownOpaque, sameRows, scanWorkers)
		}
	case *image.NRGBA:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width*4, height) {
			return ErrInvalid
		}
		pix = src.Pix[off:]
		stride = src.Stride
		premul = false
		if opts.MaxProbeBytes < 0 {
			scan = scanPNGOpaqueOnly(pix, width, height, stride, opts.KnownOpaque)
		} else {
			if height > 1 {
				sameSlab = acquirePNGSameSlab(height)
				sameRows = sameSlab.data
			}
			scan, sameValid = scanPNGImageInfo(pix, width, height, stride, false, opts.KnownOpaque, sameRows, scanWorkers)
		}
	case *image.Gray:
		off := src.PixOffset(bounds.Min.X, bounds.Min.Y)
		if !validImagePixBuffer(src.Pix, off, src.Stride, width, height) {
			return ErrInvalid
		}
		pix = src.Pix[off:]
		stride = src.Stride
		scan = scanPNGGrayInfo(pix, width, height, stride)
		if scan.bitDepth == 8 {
			directPacked = true
		} else {
			grayRepack = true
		}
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
	bitDepth := scan.bitDepth
	rowLen := width * bpp
	if bitDepth < 8 {
		rowLen = (width*int(bitDepth) + 7) / 8
	}
	level := normalizePNGLevel(opts.CompressionLevel)
	workers := opts.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	maxWorkersByBytes := max(1, (height*(rowLen+1))/(256<<10))
	if workers > maxWorkersByBytes {
		workers = maxWorkersByBytes
	}
	if workers > height/64 {
		workers = max(1, height/64)
	}
	if err := writePNGSignatureAndIHDR(w, width, height, bitDepth, colorType, opts.TextChunks); err != nil {
		return err
	}
	if colorType == 3 {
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
	srcRowBytes := width * 4
	if directPacked {
		srcRowBytes = rowLen
	} else if grayRepack {
		srcRowBytes = width
	}
	tailMask := byte(0xFF)
	if rem := width & 7; rem != 0 {
		tailMask = byte(0xFF << (8 - uint(rem)))
	}
	scanPtr := &scan
	packRowAt := func(dst []byte, y int) {
		if grayRepack {
			packPNGGrayLowBit(dst, pix[y*stride:y*stride+width], bitDepth)
			return
		}
		packPNGRow(dst, pix[y*stride:y*stride+srcRowBytes], colorType, bitDepth, premul, scanPtr)
	}
	buildBoundaryWarm := func(splitY, maxRows int, st *pngStripeState) *pngSharedWarm {
		warmRows := min(maxRows, (pngFlateWindowSize+rowLen)/(rowLen+1)+1)
		if warmRows <= 0 {
			return nil
		}
		warmStart := splitY - warmRows
		sw := acquirePNGSharedWarm(warmRows*(rowLen+1), rowLen)
		sw.rows = warmRows
		sw.refs.Store(2)
		filt := sw.filtered[:0]
		adler := uint32(1)
		prevFilter := pngFilterNonePrev
		if packed1Bit {
			needPack := packed1BitInv || tailMask != 0xFF
			if !needPack {
				var pSrc []byte
				hasP := false
				if warmStart > 0 {
					pSrc = pix[(warmStart-1)*stride : (warmStart-1)*stride+rowLen]
					hasP = true
				}
				for y := warmStart; y < splitY; y++ {
					cSrc := pix[y*stride : y*stride+rowLen]
					pos := len(filt)
					filt = filt[:pos+rowLen+1]
					if hasP && bytes.Equal(cSrc, pSrc) {
						filt[pos] = 2
						clear(filt[pos+1:])
						adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
						prevFilter = 2
					} else {
						filt[pos] = 0
						copy(filt[pos+1:], cSrc)
						adler = pngAdler32UpdateNoneRow(adler, cSrc)
						prevFilter = 0
					}
					pSrc = cSrc
					hasP = true
				}
				copy(sw.lastPacked, pSrc)
			} else {
				wRaw := st.raw[:rowLen]
				wPrev := st.prev[:rowLen]
				hasP := false
				if warmStart > 0 {
					normalizePacked1BitRow(wPrev, pix[(warmStart-1)*stride:(warmStart-1)*stride+rowLen], packed1BitInv, tailMask)
					hasP = true
				}
				for y := warmStart; y < splitY; y++ {
					normalizePacked1BitRow(wRaw, pix[y*stride:y*stride+rowLen], packed1BitInv, tailMask)
					pos := len(filt)
					filt = filt[:pos+rowLen+1]
					if hasP && bytes.Equal(wRaw, wPrev) {
						filt[pos] = 2
						clear(filt[pos+1:])
						adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
						prevFilter = 2
					} else {
						filt[pos] = 0
						copy(filt[pos+1:], wRaw)
						adler = pngAdler32UpdateNoneRow(adler, wRaw)
						wRaw, wPrev = wPrev, wRaw
						prevFilter = 0
					}
					hasP = true
				}
				copy(sw.lastPacked, wPrev)
				st.raw, st.prev = wRaw, wPrev
			}
		} else if directPacked {
			var pSrc []byte
			hasP := false
			if warmStart > 0 {
				pSrc = pix[(warmStart-1)*stride : (warmStart-1)*stride+rowLen]
				hasP = true
			}
			for y := warmStart; y < splitY; y++ {
				cSrc := pix[y*stride : y*stride+rowLen]
				pos := len(filt)
				filt = filt[:pos+rowLen+1]
				if hasP && bytes.Equal(cSrc, pSrc) {
					filt[pos] = 2
					clear(filt[pos+1:])
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					prevFilter = 2
				} else {
					var ps []byte
					if hasP {
						ps = pSrc
					}
					filterPNGRowIntoHyst(filt[pos:], cSrc, ps, bpp, colorType, bitDepth, level, &st.cand, &prevFilter)
					adler = pngAdler32Update(adler, filt[pos:])
				}
				pSrc = cSrc
				hasP = true
			}
			copy(sw.lastPacked, pSrc)
		} else {
			wRaw := st.raw[:rowLen]
			wPrev := st.prev[:rowLen]
			var pSrc []byte
			hasP := false
			if warmStart > 0 {
				pSrc = pix[(warmStart-1)*stride : (warmStart-1)*stride+srcRowBytes]
				packRowAt(wPrev, warmStart-1)
				hasP = true
			}
			for y := warmStart; y < splitY; y++ {
				cSrc := pix[y*stride : y*stride+srcRowBytes]
				isSame := false
				if hasP {
					if sameValid {
						isSame = sameRows[y]
					} else {
						isSame = bytes.Equal(cSrc, pSrc)
					}
				}
				pos := len(filt)
				filt = filt[:pos+rowLen+1]
				if isSame {
					filt[pos] = 2
					clear(filt[pos+1:])
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					prevFilter = 2
				} else {
					packRowAt(wRaw, y)
					var ps []byte
					if hasP {
						ps = wPrev
					}
					filterPNGRowIntoHyst(filt[pos:], wRaw, ps, bpp, colorType, bitDepth, level, &st.cand, &prevFilter)
					adler = pngAdler32Update(adler, filt[pos:])
					wRaw, wPrev = wPrev, wRaw
				}
				pSrc = cSrc
				hasP = true
			}
			copy(sw.lastPacked, wPrev)
			st.raw, st.prev = wRaw, wPrev
		}
		sw.filtered = filt
		sw.adler = adler
		sw.lastFilter = prevFilter
		return sw
	}
	encodeStripe := func(runCtx context.Context, dst io.Writer, startY, endY int, inWarm, outWarm *pngSharedWarm, isLast bool) (*pngStripeState, uint32, int64, error) {
		st := enc.acquire(level, dst)
		st.fw.setRowStride(rowLen + 1)
		if dst == nil {
			est := min(max((endY-startY)*rowLen/4, 64<<10), 2<<20)
			if st.buf.Cap() < est {
				st.buf.Grow(est)
			}
		}
		bufLevel := level
		needPack := !directPacked
		if packed1Bit {
			bufLevel = 1
			needPack = packed1BitInv || tailMask != 0xFF
		}
		st.ensureWorkBuffers(rowLen, bufLevel, needPack)
		prevFilter := pngFilterNonePrev
		prevPacked := false
		if inWarm != nil {
			if level != 0 && len(inWarm.filtered) > 0 {
				st.fw.presetWindow(inWarm.filtered)
			}
			if needPack && len(inWarm.lastPacked) == rowLen {
				copy(st.prev[:rowLen], inWarm.lastPacked)
				prevPacked = true
			}
			prevFilter = inWarm.lastFilter
			inWarm.release()
		}
		bodyEndY := endY
		if outWarm != nil {
			bodyEndY = endY - outWarm.rows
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
				for y := startY; y < bodyEndY; y++ {
					if (y-startY)&63 == 0 {
						if err := runCtx.Err(); err != nil {
							outWarm.release()
							return st, 0, 0, err
						}
					}
					curSrc := pix[y*stride : y*stride+rowLen]
					if hasPrev && bytes.Equal(curSrc, prevSrc) {
						if err := st.fw.writeZeroUpRow(rowLen); err != nil {
							outWarm.release()
							return st, 0, 0, err
						}
						adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
						rawBytes += int64(rowLen + 1)
						prevSrc = curSrc
						continue
					}
					if err := st.fw.writeNoneRow(curSrc); err != nil {
						outWarm.release()
						return st, 0, 0, err
					}
					adler = pngAdler32UpdateNoneRow(adler, curSrc)
					rawBytes += int64(rowLen + 1)
					prevSrc = curSrc
					hasPrev = true
				}
			} else {
				raw := st.raw[:rowLen]
				prev := st.prev[:rowLen]
				hasPrev := false
				if startY > 0 {
					if !prevPacked {
						normalizePacked1BitRow(prev, pix[(startY-1)*stride:(startY-1)*stride+rowLen], packed1BitInv, tailMask)
					}
					hasPrev = true
				}
				for y := startY; y < bodyEndY; y++ {
					if (y-startY)&63 == 0 {
						if err := runCtx.Err(); err != nil {
							outWarm.release()
							return st, 0, 0, err
						}
					}
					normalizePacked1BitRow(raw, pix[y*stride:y*stride+rowLen], packed1BitInv, tailMask)
					if hasPrev && bytes.Equal(raw, prev) {
						if err := st.fw.writeZeroUpRow(rowLen); err != nil {
							outWarm.release()
							return st, 0, 0, err
						}
						adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
						rawBytes += int64(rowLen + 1)
						continue
					}
					if err := st.fw.writeNoneRow(raw); err != nil {
						outWarm.release()
						return st, 0, 0, err
					}
					adler = pngAdler32UpdateNoneRow(adler, raw)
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
			for y := startY; y < bodyEndY; y++ {
				if (y-startY)&63 == 0 {
					if err := runCtx.Err(); err != nil {
						outWarm.release()
						return st, 0, 0, err
					}
				}
				curSrc := pix[y*stride : y*stride+rowLen]
				if hasPrev && bytes.Equal(curSrc, prevSrc) {
					if err := st.fw.writeZeroUpRow(rowLen); err != nil {
						outWarm.release()
						return st, 0, 0, err
					}
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					rawBytes += int64(rowLen + 1)
					prevSrc = curSrc
					prevFilter = 2
					continue
				}
				var pSlice []byte
				if hasPrev {
					pSlice = prevSrc
				}
				var err error
				adler, err = filterAndWritePNGRow(st.fw, adler, curSrc, pSlice, &st.cand, bpp, colorType, bitDepth, level, &prevFilter)
				if err != nil {
					outWarm.release()
					return st, 0, 0, err
				}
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
				if !prevPacked {
					packRowAt(prev, startY-1)
				}
				hasPrev = true
			}
			for y := startY; y < bodyEndY; y++ {
				if (y-startY)&63 == 0 {
					if err := runCtx.Err(); err != nil {
						outWarm.release()
						return st, 0, 0, err
					}
				}
				curSrc := pix[y*stride : y*stride+srcRowBytes]
				isSame := false
				if hasPrev {
					if sameValid {
						isSame = sameRows[y]
					} else {
						isSame = bytes.Equal(curSrc, prevSrc)
					}
				}
				if isSame {
					if err := st.fw.writeZeroUpRow(rowLen); err != nil {
						outWarm.release()
						return st, 0, 0, err
					}
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					rawBytes += int64(rowLen + 1)
					prevSrc = curSrc
					prevFilter = 2
					continue
				}
				packRowAt(raw, y)
				var pSlice []byte
				if hasPrev {
					pSlice = prev
				}
				var err error
				adler, err = filterAndWritePNGRow(st.fw, adler, raw, pSlice, &st.cand, bpp, colorType, bitDepth, level, &prevFilter)
				if err != nil {
					outWarm.release()
					return st, 0, 0, err
				}
				rawBytes += int64(rowLen + 1)
				raw, prev = prev, raw
				prevSrc = curSrc
				hasPrev = true
			}
			st.raw, st.prev = raw, prev
		}
		if outWarm != nil {
			if len(outWarm.filtered) > 0 {
				if _, err := st.fw.write(outWarm.filtered); err != nil {
					outWarm.release()
					return st, 0, 0, err
				}
				adler = pngAdler32Combine(adler, outWarm.adler, int64(len(outWarm.filtered)))
				rawBytes += int64(len(outWarm.filtered))
			}
			outWarm.release()
		}
		if dst != nil && isLast {
			if err := st.fw.close(); err != nil {
				return st, 0, 0, err
			}
		} else {
			tb, tn, err := st.fw.finishBlock(isLast)
			if err != nil {
				return st, 0, 0, err
			}
			st.tailByte = tb
			st.tailBits = tn
			st.usedStored = st.fw.usedStored
		}
		return st, adler, rawBytes, nil
	}
	var combinedAdler uint32
	if workers == 1 {
		st, adler, _, err := encodeStripe(ctx, iw, 0, height, nil, nil, true)
		enc.release(st)
		if err != nil {
			return err
		}
		combinedAdler = adler
	} else {
		var warmBounds []*pngSharedWarm
		if level != 0 {
			warmBounds = make([]*pngSharedWarm, workers-1)
			bufLevel := level
			needPack := !directPacked
			if packed1Bit {
				bufLevel = 1
				needPack = packed1BitInv || tailMask != 0xFF
			}
			if workers <= 3 {
				wSt := enc.acquireScratch()
				wSt.ensureWorkBuffers(rowLen, bufLevel, needPack)
				for wi := range workers - 1 {
					y0 := wi * height / workers
					y1 := (wi + 1) * height / workers
					warmBounds[wi] = buildBoundaryWarm(y1, y1-y0, wSt)
				}
				enc.release(wSt)
			} else {
				var bwg sync.WaitGroup
				bwg.Add(workers - 1)
				for wi := range workers - 1 {
					y0 := wi * height / workers
					y1 := (wi + 1) * height / workers
					go func(idx, splitY, maxRows int) {
						defer bwg.Done()
						wSt := enc.acquireScratch()
						wSt.ensureWorkBuffers(rowLen, bufLevel, needPack)
						warmBounds[idx] = buildBoundaryWarm(splitY, maxRows, wSt)
						enc.release(wSt)
					}(wi, y1, y1-y0)
				}
				bwg.Wait()
			}
		}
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
			var inW, outW *pngSharedWarm
			if warmBounds != nil {
				if wi > 0 {
					inW = warmBounds[wi-1]
				}
				if wi < workers-1 {
					outW = warmBounds[wi]
				}
			}
			var stripeDst io.Writer
			if wi == 0 {
				stripeDst = iw
			}
			go func(idx int, dstW io.Writer, startY, endY int, iwW, owW *pngSharedWarm, last bool) {
				st, adler, rawLen, err := encodeStripe(stripeCtx, dstW, startY, endY, iwW, owW, last)
				doneCh[idx] <- stripeResult{state: st, adler: adler, rawLen: rawLen, err: err}
			}(wi, stripeDst, y0, y1, inW, outW, isLast)
		}
		var firstErr error
		stitch := pngBitStitcher{dst: iw}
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
			if err := stitch.append(res.state.buf.Bytes(), res.state.tailByte, res.state.tailBits, res.state.usedStored); err != nil {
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
		if firstErr == nil {
			firstErr = stitch.finish()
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

// resolvePNGStreamFormat 按RFC 2083校验流式PNG配置并解析标准colorType、bitDepth、bpp与单行字节数
// 入参: opts 流式编码配置
// 返回: byte colorType, byte bitDepth, int bpp, int rowLen, bool 是否合法
func resolvePNGStreamFormat(opts PNGStreamOptions) (byte, byte, int, int, bool) {
	var ct byte
	switch opts.ColorType {
	case PNGColorAuto:
		switch {
		case opts.Gray && opts.Opaque:
			ct = 0
		case opts.Gray:
			ct = 4
		case opts.Opaque:
			ct = 2
		default:
			ct = 6
		}
	case PNGColorGray:
		ct = 0
	case PNGColorRGB:
		ct = 2
	case PNGColorIndexed:
		ct = 3
	case PNGColorGrayAlpha:
		ct = 4
	case PNGColorRGBA:
		ct = 6
	default:
		return 0, 0, 0, 0, false
	}
	bd := opts.BitDepth
	if bd == 0 {
		bd = 8
	}
	var channels int
	switch ct {
	case 0:
		if bd != 1 && bd != 2 && bd != 4 && bd != 8 && bd != 16 {
			return 0, 0, 0, 0, false
		}
		channels = 1
	case 2:
		if bd != 8 && bd != 16 {
			return 0, 0, 0, 0, false
		}
		channels = 3
	case 3:
		if (bd != 1 && bd != 2 && bd != 4 && bd != 8) || len(opts.Palette) == 0 || len(opts.Palette) > (1<<bd) {
			return 0, 0, 0, 0, false
		}
		channels = 1
	case 4:
		if bd != 8 && bd != 16 {
			return 0, 0, 0, 0, false
		}
		channels = 2
	case 6:
		if bd != 8 && bd != 16 {
			return 0, 0, 0, 0, false
		}
		channels = 4
	}
	bpp := max(1, (channels*bd+7)/8)
	rowBits := int64(opts.Width) * int64(channels) * int64(bd)
	rowLen64 := (rowBits + 7) / 8
	if rowLen64 <= 0 || rowLen64 > math.MaxInt/2 {
		return 0, 0, 0, 0, false
	}
	return ct, byte(bd), bpp, int(rowLen64), true
}

// writePNGICCPChunk 使用内置零依赖DEFLATE压缩ICC配置并写出标准RFC 2083 iCCP块
// 入参: w 输出流, name 配置名称, profile 原始ICC字节, level 压缩级别
// 返回: error 写入错误
func writePNGICCPChunk(w io.Writer, name string, profile []byte, level int) error {
	if !validPNGKeyword(name) {
		return ErrInvalid
	}
	var zbuf bytes.Buffer
	hdr := pngZlibHeader(level)
	zbuf.Write(hdr[:])
	fw := acquirePNGFlateWriter(&zbuf, level)
	_, werr := fw.write(profile)
	cerr := fw.close()
	releasePNGFlateWriter(fw)
	if werr != nil {
		return werr
	}
	if cerr != nil {
		return cerr
	}
	var sum [4]byte
	binary.BigEndian.PutUint32(sum[:], pngAdler32Update(1, profile))
	zbuf.Write(sum[:])
	payload := make([]byte, len(name)+2+zbuf.Len())
	copy(payload, name)
	payload[len(name)] = 0
	payload[len(name)+1] = 0
	copy(payload[len(name)+2:], zbuf.Bytes())
	return writePNGChunk(w, "iCCP", payload)
}

// writePNGPhysChunk 写出标准RFC 2083 pHYs物理尺寸块，Phys优先于DPI
// 入参: w 输出流, phys 可选显式物理尺寸, dpi 可选DPI分辨率
// 返回: error 写入错误
func writePNGPhysChunk(w io.Writer, phys *PNGPhys, dpi float64) error {
	var p PNGPhys
	if phys != nil {
		p = *phys
	} else if dpi > 0 && !math.IsNaN(dpi) && !math.IsInf(dpi, 0) {
		ppm := uint32(math.Round(dpi * 39.37007874015748))
		if ppm == 0 {
			return nil
		}
		p = PNGPhys{PixelsPerUnitX: ppm, PixelsPerUnitY: ppm, Unit: 1}
	} else {
		return nil
	}
	var payload [9]byte
	binary.BigEndian.PutUint32(payload[0:4], p.PixelsPerUnitX)
	binary.BigEndian.PutUint32(payload[4:8], p.PixelsPerUnitY)
	payload[8] = p.Unit
	return writePNGChunk(w, "pHYs", payload[:])
}

// writePNGPaletteChunks 将color.NRGBA调色板写出为标准PLTE与按需紧凑tRNS块
// 入参: w 输出流, pal 调色板切片(1..256)
// 返回: error 写入错误
func writePNGPaletteChunks(w io.Writer, pal []color.NRGBA) error {
	var rgb [256 * 3]byte
	var alpha [256]byte
	trnsCount := 0
	for i, c := range pal {
		rgb[i*3] = c.R
		rgb[i*3+1] = c.G
		rgb[i*3+2] = c.B
		alpha[i] = c.A
		if c.A < 255 {
			trnsCount = i + 1
		}
	}
	if err := writePNGChunk(w, "PLTE", rgb[:len(pal)*3]); err != nil {
		return err
	}
	if trnsCount > 0 {
		return writePNGChunk(w, "tRNS", alpha[:trnsCount])
	}
	return nil
}

// acquirePNGIDATWriter 从复用池按需懒初始化借出流式IDAT写入器
// 入参: dst 目标输出流
// 返回: *pngIDATWriter IDAT写入器
func acquirePNGIDATWriter(dst io.Writer) *pngIDATWriter {
	var iw *pngIDATWriter
	if v := pngIDATPool.Get(); v != nil {
		iw = v.(*pngIDATWriter)
	} else {
		iw = &pngIDATWriter{buf: make([]byte, pngIDATBufSize)}
	}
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

// acquirePNGScanSubs 从对象池按需懒初始化借出至少n个并行子扫描器
// 入参: n 所需子扫描器数量
// 返回: *pngScanSubsBuf 池化子扫描器容器
func acquirePNGScanSubs(n int) *pngScanSubsBuf {
	var sb *pngScanSubsBuf
	if v := pngScanSubsPool.Get(); v != nil {
		sb = v.(*pngScanSubsBuf)
		if cap(sb.subs) >= n {
			sb.subs = sb.subs[:n]
			return sb
		}
		sb.subs = make([]pngStreamScanner, n)
		return sb
	}
	return &pngScanSubsBuf{subs: make([]pngStreamScanner, n)}
}

// releasePNGScanSubs 将常规规模子扫描器容器归还对象池并释放超大峰值切片
// 入参: sb 待归还子扫描器容器
func releasePNGScanSubs(sb *pngScanSubsBuf) {
	if sb == nil || cap(sb.subs) == 0 || cap(sb.subs) > 32 {
		return
	}
	sb.subs = sb.subs[:0]
	pngScanSubsPool.Put(sb)
}

// acquirePNGSharedWarm 从对象池按需借出相邻压缩块边界共享预滤波窗口
// 入参: filtBytes 预滤波字节容量, rowLen 末行打包字节长度
// 返回: *pngSharedWarm 池化共享窗口对象
func acquirePNGSharedWarm(filtBytes, rowLen int) *pngSharedWarm {
	var sw *pngSharedWarm
	if v := pngSharedWarmPool.Get(); v != nil {
		sw = v.(*pngSharedWarm)
	} else {
		sw = &pngSharedWarm{}
	}
	if cap(sw.filtered) < filtBytes {
		sw.filtered = make([]byte, 0, filtBytes)
	} else {
		sw.filtered = sw.filtered[:0]
	}
	if cap(sw.lastPacked) < rowLen {
		sw.lastPacked = make([]byte, rowLen)
	} else {
		sw.lastPacked = sw.lastPacked[:rowLen]
	}
	sw.adler = 1
	sw.rows = 0
	sw.lastFilter = pngFilterNonePrev
	sw.refs.Store(0)
	return sw
}

// release 原子扣减共享预滤波窗口引用并在归零后回收至池（释放超常规峰值切片）
func (sw *pngSharedWarm) release() {
	if sw == nil || sw.refs.Add(-1) != 0 {
		return
	}
	if cap(sw.filtered) > pngFlateWindowSize*2 {
		sw.filtered = nil
	} else {
		sw.filtered = sw.filtered[:0]
	}
	if cap(sw.lastPacked) > pngEncoderMaxRowCap {
		sw.lastPacked = nil
	}
	sw.rows = 0
	pngSharedWarmPool.Put(sw)
}

// done 原子扣减探测资源组引用并在归零瞬间即时释放64KB分块Arena与辅助行表
func (g *pngProbeReleaseGroup) done() {
	if g == nil || g.rem.Add(-1) != 0 {
		return
	}
	if g.rowsBuf != nil {
		releasePNGProbeRows(g.rowsBuf)
		g.rowsBuf = nil
	}
	if g.sameSlab != nil {
		releasePNGSameSlab(g.sameSlab)
		g.sameSlab = nil
	}
	g.arena.release()
}

// releaseSurface 原子扣减分片底层表面引用并在归零瞬间归还表面
func (p *pngChunkPart) releaseSurface() {
	if p.surf == nil {
		return
	}
	if p.surfRefs == nil || p.surfRefs.Add(-1) == 0 {
		p.surf.Release()
	}
	p.surf = nil
	p.surfRefs = nil
}

// acquirePNGSameSlab 从对象池借用长度为n的相邻行相等标记切片缓冲
// 入参: n 所需行数
// 返回: *pngSameSlabBuf 池化切片缓冲指针
func acquirePNGSameSlab(n int) *pngSameSlabBuf {
	if v := pngSameSlabPool.Get(); v != nil {
		sb := v.(*pngSameSlabBuf)
		if cap(sb.data) >= n {
			sb.data = sb.data[:n]
			return sb
		}
		sb.data = make([]bool, n)
		return sb
	}
	return &pngSameSlabBuf{data: make([]bool, n)}
}

// releasePNGSameSlab 将常规容量行相等标记切片缓冲归还对象池
// 入参: sb 待归还切片缓冲指针
func releasePNGSameSlab(sb *pngSameSlabBuf) {
	if sb == nil || cap(sb.data) == 0 || cap(sb.data) > 32768 {
		return
	}
	sb.data = sb.data[:0]
	pngSameSlabPool.Put(sb)
}

// acquirePNGPrevRow 从对象池借用长度为n的前一行像素暂存切片缓冲
// 入参: n 所需字节数
// 返回: *pngPrevRowBuf 池化切片缓冲指针
func acquirePNGPrevRow(n int) *pngPrevRowBuf {
	if v := pngPrevRowPool.Get(); v != nil {
		rb := v.(*pngPrevRowBuf)
		if cap(rb.data) >= n {
			rb.data = rb.data[:n]
			return rb
		}
		rb.data = make([]byte, n)
		return rb
	}
	return &pngPrevRowBuf{data: make([]byte, n)}
}

// releasePNGPrevRow 将常规容量前一行像素切片缓冲归还对象池
// 入参: rb 待归还切片缓冲指针
func releasePNGPrevRow(rb *pngPrevRowBuf) {
	if rb == nil || cap(rb.data) == 0 || cap(rb.data) > pngEncoderMaxBufCap {
		return
	}
	rb.data = rb.data[:0]
	pngPrevRowPool.Put(rb)
}

// normalizePNGLevel 将用户压缩级别规范至[0..9]，PNGNoCompression映射为0，其余非正值默认取级别5
// 入参: level 原始压缩级别
// 返回: int 规范压缩级别
func normalizePNGLevel(level int) int {
	if level == PNGNoCompression {
		return FlateNoCompression
	}
	if level <= 0 {
		return 5
	}
	if level > 9 {
		return 9
	}
	return level
}

// writePNGSignatureAndIHDR 写出标准RFC 2083 PNG签名、指定位深IHDR与可选tEXt元数据块
// 入参: w 输出流, width 宽度, height 高度, bitDepth 位深(1/2/4/8/16), colorType 颜色类型, chunks 可选文本块
// 返回: error 写入错误
func writePNGSignatureAndIHDR(w io.Writer, width, height int, bitDepth, colorType byte, chunks []PNGTextChunk) error {
	if err := validatePNGTextChunks(chunks); err != nil {
		return err
	}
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

// encodePNGFallback 对16-bit图像与其他非8位平面图像保留原生位深执行标准PNG编码并支持插入tEXt元数据块
// 入参: w 输出流, img 源图像, chunks 可选文本块
// 返回: error 编码或写入错误
func encodePNGFallback(w io.Writer, img image.Image, chunks []PNGTextChunk) error {
	if err := validatePNGTextChunks(chunks); err != nil {
		return err
	}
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

// pngImageOpaqueFrom 从指定行起通过AVX2/NEON或纯Go展开高速检查RGBA或NRGBA图像剩余区域是否全不透明
// 入参: pix 像素切片, width 宽度, height 高度, stride 行字节跨度, startY 起始行号
// 返回: bool 是否剩余像素Alpha均为255
func pngImageOpaqueFrom(pix []byte, width, height, stride, startY int) bool {
	rowBytes := width * 4
	if stride == rowBytes && startY < height {
		return simdRGBAAllOpaque(pix[startY*stride : height*stride])
	}
	for y := startY; y < height; y++ {
		if !simdRGBAAllOpaque(pix[y*stride : y*stride+rowBytes]) {
			return false
		}
	}
	return true
}

// scanPNGGrayInfo 单遍扫描8位灰度图判定可无损缩减的Gray1/Gray2/Gray4/Gray8位深
// 入参: pix 灰度像素切片, width 宽度, height 高度, stride 行跨度
// 返回: pngScanResult 灰度无损编码格式
func scanPNGGrayInfo(pix []byte, width, height, stride int) pngScanResult {
	g1, g2, g4 := true, true, true
	for y := range height {
		row := pix[y*stride : y*stride+width]
		if y > 0 && bytes.Equal(row, pix[(y-1)*stride:(y-1)*stride+width]) {
			continue
		}
		for _, v := range row {
			if g1 && v != 0 && v != 255 {
				g1 = false
			}
			if g2 && (v&3)*0x55 != v {
				g2 = false
			}
			if g4 && (v>>4)*17 != v {
				g4 = false
				return pngScanResult{colorType: 0, bitDepth: 8, bpp: 1}
			}
		}
	}
	if g1 {
		return pngScanResult{colorType: 0, bitDepth: 1, bpp: 1}
	}
	if g2 {
		return pngScanResult{colorType: 0, bitDepth: 2, bpp: 1}
	}
	if g4 {
		return pngScanResult{colorType: 0, bitDepth: 4, bpp: 1}
	}
	return pngScanResult{colorType: 0, bitDepth: 8, bpp: 1}
}

// scanPNGOpaqueOnly 跳过调色板扫描仅通过SIMD高速判定RGB24或RGBA32无损色彩类型
// 入参: pix 像素切片, width 宽度, height 高度, stride 行跨度, knownOpaque 是否已知全不透明
// 返回: pngScanResult RGB24或RGBA32编码格式
func scanPNGOpaqueOnly(pix []byte, width, height, stride int, knownOpaque bool) pngScanResult {
	if knownOpaque || pngImageOpaqueFrom(pix, width, height, stride, 0) {
		return pngScanResult{colorType: 2, bitDepth: 8, bpp: 3}
	}
	return pngScanResult{colorType: 6, bitDepth: 8, bpp: 4}
}

// scanPNGImageInfo 按并发度融合扫描RGBA或NRGBA源图同时判定不透明、Gray1/2/4/8与256色无损调色板，并返回sameRows是否全图有效
// 入参: pix 像素切片, width 宽度, height 高度, stride 行字节跨度, premul 是否预乘, knownOpaque 调用方是否确认全不透明, sameRows 可选相邻行相等输出切片, workers 并发扫描度
// 返回: pngScanResult 无损颜色类型与可选调色板查找表, bool sameRows是否全图完整有效
func scanPNGImageInfo(pix []byte, width, height, stride int, premul, knownOpaque bool, sameRows []bool, workers int) (pngScanResult, bool) {
	var sc pngStreamScanner
	sc.init(premul, knownOpaque)
	if sc.scanBandSame(pix, width, height, stride, nil, sameRows, workers) {
		if knownOpaque {
			return pngScanResult{colorType: 2, bitDepth: 8, bpp: 3}, false
		}
		if !sc.opaque {
			return pngScanResult{colorType: 6, bitDepth: 8, bpp: 4}, false
		}
		if pngImageOpaqueFrom(pix, width, height, stride, 0) {
			return pngScanResult{colorType: 2, bitDepth: 8, bpp: 3}, false
		}
		return pngScanResult{colorType: 6, bitDepth: 8, bpp: 4}, false
	}
	return sc.finish(int64(width) * int64(height)), len(sameRows) >= height
}

// packPNGGrayLowBit 将8位灰度行无损打包为1/2/4-bit高位优先紧凑字节行
// 入参: dst 输出打包行, src 源8位灰度行, bitDepth 目标位深(1/2/4)
func packPNGGrayLowBit(dst, src []byte, bitDepth byte) {
	n := len(src)
	switch bitDepth {
	case 1:
		di := 0
		var acc byte
		shift := uint(7)
		for i := range n {
			acc |= (src[i] >> 7) << shift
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
		for i := range n {
			acc |= (src[i] >> 6) << shift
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
		i := 0
		for ; i+2 <= n; i += 2 {
			dst[di] = (src[i] & 0xF0) | (src[i+1] >> 4)
			di++
		}
		if i < n {
			dst[di] = src[i] & 0xF0
		}
	default:
		copy(dst, src)
	}
}

// packPNGRow 将源RGBA或NRGBA扫描行按目标RFC 2083颜色类型与位深打包为紧凑字节行
// 入参: dst 输出紧凑行, src 源4字节像素行, colorType 目标颜色类型(0/2/3/4/6), bitDepth 目标位深, premul 源像素是否预乘, scan 调色板查找结构
func packPNGRow(dst, src []byte, colorType, bitDepth byte, premul bool, scan *pngScanResult) {
	n := len(src)
	switch colorType {
	case 0:
		switch bitDepth {
		case 1:
			di := 0
			var acc byte
			shift := uint(7)
			for si := 0; si < n; si += 4 {
				acc |= (src[si] >> 7) << shift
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
				acc |= (src[si] >> 6) << shift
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
				dst[di] = (src[si] & 0xF0) | (src[si+4] >> 4)
				di++
			}
			if si < n {
				dst[di] = src[si] & 0xF0
			}
		default:
			simdPackRGBAtoGray8(dst, src, n>>2)
		}
	case 2:
		simdPackRGBAtoRGB24(dst, src, n>>2)
	case 3:
		var lastRaw uint32
		var lastIdx byte
		hasLast := false
		lookupRaw := func(raw uint32) byte {
			if hasLast && raw == lastRaw {
				return lastIdx
			}
			lastRaw = raw
			hasLast = true
			if !premul || raw >= 0xFF000000 {
				slot := ((raw * 0x9e3779b1) >> 23) & pngPalHashMask
				if scan.hashKeys[slot] == raw && scan.hashVals[slot] != 0 {
					lastIdx = byte(scan.hashVals[slot] - 1)
					return lastIdx
				}
			}
			lastIdx = scan.lookupPaletteCold(raw, premul)
			return lastIdx
		}
		switch bitDepth {
		case 1:
			di := 0
			var acc byte
			shift := uint(7)
			for si := 0; si < n; si += 4 {
				acc |= lookupRaw(binary.LittleEndian.Uint32(src[si:])) << shift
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
			si := 0
			for ; si+16 <= n; si += 16 {
				dst[di] = lookupRaw(binary.LittleEndian.Uint32(src[si:]))<<6 |
					lookupRaw(binary.LittleEndian.Uint32(src[si+4:]))<<4 |
					lookupRaw(binary.LittleEndian.Uint32(src[si+8:]))<<2 |
					lookupRaw(binary.LittleEndian.Uint32(src[si+12:]))
				di++
			}
			if si < n {
				var acc byte
				shift := uint(6)
				for ; si < n; si += 4 {
					acc |= lookupRaw(binary.LittleEndian.Uint32(src[si:])) << shift
					shift -= 2
				}
				dst[di] = acc
			}
		case 4:
			di := 0
			si := 0
			for ; si+8 <= n; si += 8 {
				dst[di] = lookupRaw(binary.LittleEndian.Uint32(src[si:]))<<4 | lookupRaw(binary.LittleEndian.Uint32(src[si+4:]))
				di++
			}
			if si < n {
				dst[di] = lookupRaw(binary.LittleEndian.Uint32(src[si:])) << 4
			}
		default:
			di := 0
			si := 0
			var lastPair uint64
			var fill4 uint32
			var fill8 uint64
			for si < n {
				if hasLast {
					for si+32 <= n &&
						binary.LittleEndian.Uint64(src[si:]) == lastPair &&
						binary.LittleEndian.Uint64(src[si+8:]) == lastPair &&
						binary.LittleEndian.Uint64(src[si+16:]) == lastPair &&
						binary.LittleEndian.Uint64(src[si+24:]) == lastPair {
						binary.LittleEndian.PutUint64(dst[di:], fill8)
						si += 32
						di += 8
					}
					for si+16 <= n && binary.LittleEndian.Uint64(src[si:]) == lastPair && binary.LittleEndian.Uint64(src[si+8:]) == lastPair {
						binary.LittleEndian.PutUint32(dst[di:], fill4)
						si += 16
						di += 4
					}
					if si >= n {
						break
					}
				}
				raw := binary.LittleEndian.Uint32(src[si:])
				si += 4
				if !hasLast || raw != lastRaw {
					lastRaw = raw
					lastPair = uint64(raw) | uint64(raw)<<32
					if !premul || raw >= 0xFF000000 {
						slot := ((raw * 0x9e3779b1) >> 23) & pngPalHashMask
						if scan.hashKeys[slot] == raw && scan.hashVals[slot] != 0 {
							lastIdx = byte(scan.hashVals[slot] - 1)
						} else {
							lastIdx = scan.lookupPaletteCold(raw, premul)
						}
					} else {
						lastIdx = scan.lookupPaletteCold(raw, premul)
					}
					fill4 = uint32(lastIdx) * 0x01010101
					fill8 = uint64(fill4) | uint64(fill4)<<32
					hasLast = true
				}
				dst[di] = lastIdx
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

// buildPNGSharedWarmRGBA 对相邻压缩块边界的RGBA预热行执行单次打包、滞后滤波与Adler-32计算，消除块间重复计算
// 入参: enc 可选复用编码器, pix 像素起始切片, stride 行字节跨度, startY 起始行号, rows 预热行数, prevSrc 上一行原始RGBA(可nil), prevPacked 上一行已打包字节(可nil), width 图像宽度, scan 目标格式, level 压缩级别, premul 源像素是否预乘
// 返回: *pngSharedWarm 引用计数初始化为2的共享预滤波窗口
func buildPNGSharedWarmRGBA(enc *PNGEncoder, pix []byte, stride, startY, rows int, prevSrc, prevPacked []byte, width int, scan *pngScanResult, level int, premul bool) *pngSharedWarm {
	if rows <= 0 || level == 0 {
		return nil
	}
	colorType := scan.colorType
	bitDepth := scan.bitDepth
	if bitDepth == 0 {
		bitDepth = 8
	}
	bpp := scan.bpp
	rowLen := width * bpp
	if bitDepth < 8 {
		rowLen = (width*int(bitDepth) + 7) / 8
	}
	srcRowBytes := width * 4
	st := enc.acquireScratch()
	defer enc.release(st)
	st.ensureWorkBuffers(rowLen, level, true)
	sw := acquirePNGSharedWarm(rows*(rowLen+1), rowLen)
	sw.rows = rows
	sw.refs.Store(2)
	filt := sw.filtered[:0]
	adler := uint32(1)
	prevFilter := pngFilterNonePrev
	raw := st.raw[:rowLen]
	prev := st.prev[:rowLen]
	hasPrev := false
	var pSrc []byte
	if len(prevSrc) == srcRowBytes {
		pSrc = prevSrc
		packPNGRow(prev, prevSrc, colorType, bitDepth, premul, scan)
		hasPrev = true
	} else if len(prevPacked) == rowLen {
		copy(prev, prevPacked)
		hasPrev = true
	}
	for i := range rows {
		cSrc := pix[(startY+i)*stride : (startY+i)*stride+srcRowBytes]
		pos := len(filt)
		filt = filt[:pos+rowLen+1]
		if len(pSrc) == srcRowBytes && bytes.Equal(cSrc, pSrc) {
			filt[pos] = 2
			clear(filt[pos+1:])
			adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
			prevFilter = 2
			pSrc = cSrc
			continue
		}
		packPNGRow(raw, cSrc, colorType, bitDepth, premul, scan)
		if len(pSrc) == 0 && hasPrev && bytes.Equal(raw, prev) {
			filt[pos] = 2
			clear(filt[pos+1:])
			adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
			prevFilter = 2
			pSrc = cSrc
			continue
		}
		var ps []byte
		if hasPrev {
			ps = prev
		}
		filterPNGRowIntoHyst(filt[pos:], raw, ps, bpp, colorType, bitDepth, level, &st.cand, &prevFilter)
		adler = pngAdler32Update(adler, filt[pos:])
		raw, prev = prev, raw
		pSrc = cSrc
		hasPrev = true
	}
	copy(sw.lastPacked, prev)
	st.raw, st.prev = raw, prev
	sw.filtered = filt
	sw.adler = adler
	sw.lastFilter = prevFilter
	return sw
}

// buildPNGSharedWarmProbe 对1B/px探测条带末尾预热行执行单次解包、滞后滤波与Adler-32计算，消除块间重复计算
// 入参: enc 可选复用编码器, pb 探测条带, startY 起始行号, rows 预热行数, prevBandLastIdx 前一条带末行索引切片(可nil), colors 256色表, remap 映射表(nil表示流式目标色型), width 图像宽度, scan 目标格式, level 压缩级别
// 返回: *pngSharedWarm 引用计数初始化为2的共享预滤波窗口
func buildPNGSharedWarmProbe(enc *PNGEncoder, pb *pngProbeBand, startY, rows int, prevBandLastIdx []byte, colors *[256]pngPalEntry, remap *[256]byte, width int, scan *pngScanResult, level int) *pngSharedWarm {
	if rows <= 0 || level == 0 || pb == nil {
		return nil
	}
	colorType := scan.colorType
	bitDepth := scan.bitDepth
	if bitDepth == 0 {
		bitDepth = 8
	}
	bpp := scan.bpp
	rowLen := width * bpp
	if bitDepth < 8 {
		rowLen = (width*int(bitDepth) + 7) / 8
	}
	st := enc.acquireScratch()
	defer enc.release(st)
	st.ensureWorkBuffers(rowLen, level, true)
	sw := acquirePNGSharedWarm(rows*(rowLen+1), rowLen)
	sw.rows = rows
	sw.refs.Store(2)
	filt := sw.filtered[:0]
	adler := uint32(1)
	prevFilter := pngFilterNonePrev
	raw := st.raw[:rowLen]
	prev := st.prev[:rowLen]
	curIdx := prevBandLastIdx
	rIdx := 0
	for ry := range startY {
		if !pb.same[ry] {
			curIdx = pb.rows[rIdx]
			rIdx++
		}
	}
	hasPrev := false
	if len(curIdx) == width {
		if remap != nil {
			packProbeRowToScan(prev, curIdx, remap, colors, scan)
		} else {
			unpackProbeRowToTarget(prev, curIdx, colors, colorType)
		}
		hasPrev = true
	}
	for i := range rows {
		ry := startY + i
		pos := len(filt)
		filt = filt[:pos+rowLen+1]
		if pb.same[ry] && hasPrev {
			filt[pos] = 2
			clear(filt[pos+1:])
			adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
			prevFilter = 2
			continue
		}
		if !pb.same[ry] {
			curIdx = pb.rows[rIdx]
			rIdx++
			if remap != nil {
				packProbeRowToScan(raw, curIdx, remap, colors, scan)
			} else {
				unpackProbeRowToTarget(raw, curIdx, colors, colorType)
			}
		} else {
			copy(raw, prev)
		}
		var ps []byte
		if hasPrev {
			ps = prev
		}
		filterPNGRowIntoHyst(filt[pos:], raw, ps, bpp, colorType, bitDepth, level, &st.cand, &prevFilter)
		adler = pngAdler32Update(adler, filt[pos:])
		raw, prev = prev, raw
		hasPrev = true
	}
	copy(sw.lastPacked, prev)
	st.raw, st.prev = raw, prev
	sw.filtered = filt
	sw.adler = adler
	sw.lastFilter = prevFilter
	return sw
}

// encodePNGStreamChunk 流式消费投递至单个自适应DEFLATE压缩块的多段像素或探测分片并零重复复用边界共享预热窗口
// 入参: ctx 取消Context, enc 可选复用编码器, dst 目标输出流(首块直写iw，非首块为nil写入st.buf), feed 分片输入通道, inWarm 前块边界共享预滤波窗口(可nil), width 图像宽度, estRows 块预估行数, scan 目标格式, level 压缩级别, isLast 是否末压缩块
// 返回: *pngStripeState 压缩结果状态, uint32 块Adler-32, int64 滤波后原始字节数, error 错误信息
func encodePNGStreamChunk(ctx context.Context, enc *PNGEncoder, dst io.Writer, feed <-chan pngChunkPart, inWarm *pngSharedWarm, width, estRows int, scan *pngScanResult, level int, isLast bool) (*pngStripeState, uint32, int64, error) {
	colorType := scan.colorType
	bitDepth := scan.bitDepth
	if bitDepth == 0 {
		bitDepth = 8
	}
	bpp := scan.bpp
	rowLen := width * bpp
	if bitDepth < 8 {
		rowLen = (width*int(bitDepth) + 7) / 8
	}
	srcRowBytes := width * 4
	st := enc.acquire(level, dst)
	st.fw.setRowStride(rowLen + 1)
	if dst == nil && estRows > 0 {
		est := min(max(estRows*rowLen/4, 64<<10), 2<<20)
		if st.buf.Cap() < est {
			st.buf.Grow(est)
		}
	}
	st.ensureWorkBuffers(rowLen, level, true)
	raw := st.raw[:rowLen]
	prev := st.prev[:rowLen]
	hasPrev := false
	prevFilter := pngFilterNonePrev
	if inWarm != nil {
		if level != 0 && len(inWarm.filtered) > 0 {
			st.fw.presetWindow(inWarm.filtered)
		}
		if len(inWarm.lastPacked) == rowLen {
			copy(prev, inWarm.lastPacked)
			hasPrev = true
		}
		prevFilter = inWarm.lastFilter
		inWarm.release()
	}
	var prevSrcBuf *pngPrevRowBuf
	defer func() {
		releasePNGPrevRow(prevSrcBuf)
	}()
	hasPrevSrc := false
	adler := uint32(1)
	var rawBytes int64
	var chunkErr error
	for part := range feed {
		if chunkErr != nil {
			part.releaseSurface()
			part.outWarm.release()
			part.probeGroup.done()
			continue
		}
		if part.hasProbe {
			pb := &part.probeBand
			rowIdx := 0
			var lastIdx []byte
			for ry := range part.probeYOff {
				if !pb.same[ry] {
					lastIdx = pb.rows[rowIdx]
					rowIdx++
				}
			}
			for i := range part.rows {
				if i&63 == 0 {
					if err := ctx.Err(); err != nil {
						chunkErr = err
						break
					}
				}
				ry := part.probeYOff + i
				if pb.same[ry] && hasPrev && level != 0 {
					if err := st.fw.writeZeroUpRow(rowLen); err != nil {
						chunkErr = err
						break
					}
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					rawBytes += int64(rowLen + 1)
					prevFilter = 2
					continue
				}
				if !pb.same[ry] {
					lastIdx = pb.rows[rowIdx]
					rowIdx++
					unpackProbeRowToTarget(raw, lastIdx, part.probeColors, colorType)
				} else if len(lastIdx) == width {
					unpackProbeRowToTarget(raw, lastIdx, part.probeColors, colorType)
				} else {
					copy(raw, prev)
				}
				var pSlice []byte
				if hasPrev {
					pSlice = prev
				}
				var err error
				adler, err = filterAndWritePNGRow(st.fw, adler, raw, pSlice, &st.cand, bpp, colorType, bitDepth, level, &prevFilter)
				if err != nil {
					chunkErr = err
					break
				}
				rawBytes += int64(rowLen + 1)
				raw, prev = prev, raw
				hasPrev = true
			}
			hasPrevSrc = false
			part.probeGroup.done()
		} else if part.surf != nil && part.rows > 0 {
			pix := part.surf.Data
			stride := part.surf.Stride
			var prevRow []byte
			if hasPrevSrc && prevSrcBuf != nil {
				prevRow = prevSrcBuf.data[:srcRowBytes]
			}
			for i := range part.rows {
				if i&63 == 0 {
					if err := ctx.Err(); err != nil {
						chunkErr = err
						break
					}
				}
				curSrc := pix[(part.yOff+i)*stride : (part.yOff+i)*stride+srcRowBytes]
				if hasPrev && len(prevRow) == srcRowBytes && level != 0 && bytes.Equal(curSrc, prevRow) {
					if err := st.fw.writeZeroUpRow(rowLen); err != nil {
						chunkErr = err
						break
					}
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					rawBytes += int64(rowLen + 1)
					prevRow = curSrc
					prevFilter = 2
					continue
				}
				packPNGRow(raw, curSrc, colorType, bitDepth, true, scan)
				if hasPrev && len(prevRow) == 0 && level != 0 && bytes.Equal(raw, prev) {
					if err := st.fw.writeZeroUpRow(rowLen); err != nil {
						chunkErr = err
						break
					}
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					rawBytes += int64(rowLen + 1)
					prevRow = curSrc
					prevFilter = 2
					continue
				}
				var pSlice []byte
				if hasPrev {
					pSlice = prev
				}
				var err error
				adler, err = filterAndWritePNGRow(st.fw, adler, raw, pSlice, &st.cand, bpp, colorType, bitDepth, level, &prevFilter)
				if err != nil {
					chunkErr = err
					break
				}
				rawBytes += int64(rowLen + 1)
				raw, prev = prev, raw
				prevRow = curSrc
				hasPrev = true
			}
			if chunkErr == nil && part.outWarm == nil && len(prevRow) == srcRowBytes {
				if prevSrcBuf == nil {
					prevSrcBuf = acquirePNGPrevRow(srcRowBytes)
				}
				copy(prevSrcBuf.data[:srcRowBytes], prevRow)
				hasPrevSrc = true
			} else {
				hasPrevSrc = false
			}
			part.releaseSurface()
		} else if part.surf != nil {
			part.releaseSurface()
		}
		if part.outWarm != nil {
			if chunkErr == nil && len(part.outWarm.filtered) > 0 {
				if _, err := st.fw.write(part.outWarm.filtered); err != nil {
					chunkErr = err
				} else {
					adler = pngAdler32Combine(adler, part.outWarm.adler, int64(len(part.outWarm.filtered)))
					rawBytes += int64(len(part.outWarm.filtered))
				}
			}
			part.outWarm.release()
		}
	}
	st.raw, st.prev = raw, prev
	if chunkErr != nil {
		return st, 0, 0, chunkErr
	}
	tb, tn, err := st.fw.finishBlock(isLast)
	if err != nil {
		return st, 0, 0, err
	}
	st.tailByte = tb
	st.tailBits = tn
	st.usedStored = st.fw.usedStored
	return st, adler, rawBytes, nil
}

// filterPNGRowBest 评估5种RFC 2083行滤波器并与filterPNGRowInto逐字节一致
// 入参: cur 当前行, prev 上一行（首行为nil）, bpp 每像素字节数, colorType 颜色类型, bitDepth 位深, cand 5路复用候选缓冲
// 返回: []byte 带1字节滤镜类型头的最佳滤波行切片
func filterPNGRowBest(cur, prev []byte, bpp int, colorType, bitDepth byte, cand *[5][]byte) []byte {
	return filterPNGRowCandHyst(cur, prev, bpp, colorType, bitDepth, 5, cand, nil)
}

// pngAdler32Update 调度AVX2/NEON纯Go汇编或纯Go回退增量更新Adler-32校验和
// 入参: adler 当前校验和, p 待累加字节切片
// 返回: uint32 更新后校验和
func pngAdler32Update(adler uint32, p []byte) uint32 {
	return simdAdler32Update(adler, p)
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

// validPNGKeyword 校验PNG块关键字或ICC配置名非空且不含破坏块分隔的NUL字节
// 入参: s 待校验名称
// 返回: bool 是否可安全写入NUL分隔字段
func validPNGKeyword(s string) bool {
	if len(s) == 0 {
		return false
	}
	for i := range len(s) {
		if s[i] == 0 {
			return false
		}
	}
	return true
}

// validatePNGTextChunks 按RFC 2083校验全部tEXt元数据块关键字与载荷不含NUL字节
// 入参: chunks 文本块列表
// 返回: error 校验错误
func validatePNGTextChunks(chunks []PNGTextChunk) error {
	for _, tc := range chunks {
		if !validPNGKeyword(tc.Keyword) {
			return ErrInvalid
		}
		for i := range len(tc.Text) {
			if tc.Text[i] == 0 {
				return ErrInvalid
			}
		}
	}
	return nil
}

// writePNGTextChunks 依次校验并写出标准RFC 2083 PNG tEXt元数据块
// 入参: w 输出流, chunks 文本块列表
// 返回: error 校验或写入错误
func writePNGTextChunks(w io.Writer, chunks []PNGTextChunk) error {
	if err := validatePNGTextChunks(chunks); err != nil {
		return err
	}
	for _, tc := range chunks {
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

// packPNGRowAlpha 将含Alpha的RGBA或NRGBA扫描行打包为非预乘RGBA行，8像素全不透明/全透明走64-bit SWAR快路径，半透明像素无除法精确反预乘
// 入参: dst 输出扫描行, src 源4字节像素行, premul 源像素是否预乘
func packPNGRowAlpha(dst, src []byte, premul bool) {
	if !premul {
		copy(dst, src)
		return
	}
	n := len(src)
	if n == 0 {
		return
	}
	_ = dst[n-1]
	_ = src[n-1]
	const alphaMask64 = uint64(0xFF000000FF000000)
	si := 0
	for ; si+32 <= n; si += 32 {
		w0 := binary.LittleEndian.Uint64(src[si:])
		w1 := binary.LittleEndian.Uint64(src[si+8:])
		w2 := binary.LittleEndian.Uint64(src[si+16:])
		w3 := binary.LittleEndian.Uint64(src[si+24:])
		if (w0&w1&w2&w3)&alphaMask64 == alphaMask64 {
			binary.LittleEndian.PutUint64(dst[si:], w0)
			binary.LittleEndian.PutUint64(dst[si+8:], w1)
			binary.LittleEndian.PutUint64(dst[si+16:], w2)
			binary.LittleEndian.PutUint64(dst[si+24:], w3)
			continue
		}
		if (w0|w1|w2|w3)&alphaMask64 == 0 {
			binary.LittleEndian.PutUint64(dst[si:], 0)
			binary.LittleEndian.PutUint64(dst[si+8:], 0)
			binary.LittleEndian.PutUint64(dst[si+16:], 0)
			binary.LittleEndian.PutUint64(dst[si+24:], 0)
			continue
		}
		end := si + 32
		for j := si; j < end; j += 4 {
			a := src[j+3]
			if a == 255 {
				binary.LittleEndian.PutUint32(dst[j:], binary.LittleEndian.Uint32(src[j:]))
			} else if a == 0 {
				binary.LittleEndian.PutUint32(dst[j:], 0)
			} else {
				rec := unpremulRecip[a]
				r, g, b := src[j], src[j+1], src[j+2]
				if r > a {
					r = a
				}
				if g > a {
					g = a
				}
				if b > a {
					b = a
				}
				dst[j] = uint8((uint32(r) * rec) >> 24)
				dst[j+1] = uint8((uint32(g) * rec) >> 24)
				dst[j+2] = uint8((uint32(b) * rec) >> 24)
				dst[j+3] = a
			}
		}
	}
	for ; si < n; si += 4 {
		a := src[si+3]
		if a == 255 {
			binary.LittleEndian.PutUint32(dst[si:], binary.LittleEndian.Uint32(src[si:]))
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

// acquirePNGProbeRows 从对象池借用唯一行索引切片缓冲
// 入参: hint 建议容量
// 返回: *pngProbeRowsBuf 池化切片缓冲
func acquirePNGProbeRows(hint int) *pngProbeRowsBuf {
	if v := pngProbeRowsPool.Get(); v != nil {
		rb := v.(*pngProbeRowsBuf)
		rb.rows = rb.rows[:0]
		return rb
	}
	return &pngProbeRowsBuf{rows: make([][]byte, 0, min(max(hint, 64), 4096))}
}

// releasePNGProbeRows 清理引用并将常规容量唯一行索引切片归还对象池
// 入参: rb 待归还缓冲指针
func releasePNGProbeRows(rb *pngProbeRowsBuf) {
	if rb == nil || cap(rb.rows) == 0 || cap(rb.rows) > 16384 {
		return
	}
	clear(rb.rows)
	rb.rows = rb.rows[:0]
	pngProbeRowsPool.Put(rb)
}

// unpackProbeRowToTarget 将1B/px探测索引行查表无损还原为目标流式打包行(Gray8/RGB24/GrayAlpha8/RGBA32)
// 入参: dst 输出打包行, idxRow 1B索引行, colors 256色表, colorType 目标PNG颜色类型(0/2/4/6)
func unpackProbeRowToTarget(dst, idxRow []byte, colors *[256]pngPalEntry, colorType byte) {
	switch colorType {
	case 0:
		for i, idx := range idxRow {
			dst[i] = byte(colors[idx].color)
		}
	case 2:
		di := 0
		for _, idx := range idxRow {
			c := colors[idx].color
			dst[di] = byte(c)
			dst[di+1] = byte(c >> 8)
			dst[di+2] = byte(c >> 16)
			di += 3
		}
	case 4:
		di := 0
		for _, idx := range idxRow {
			c := colors[idx].color
			dst[di] = byte(c)
			dst[di+1] = byte(c >> 24)
			di += 2
		}
	default:
		for i, idx := range idxRow {
			binary.LittleEndian.PutUint32(dst[i*4:], colors[idx].color)
		}
	}
}

// unpackProbeRowToNRGBA 将1B/px探测索引行查表无损还原为4B非预乘RGBA行
// 入参: dst 输出4B非预乘RGBA行, idxRow 1B索引行, colors 256色表
func unpackProbeRowToNRGBA(dst, idxRow []byte, colors *[256]pngPalEntry) {
	for i, idx := range idxRow {
		binary.LittleEndian.PutUint32(dst[i*4:], colors[idx].color)
	}
}

// packProbeRowToScan 将1B/px探测索引行通过remap映射表无损打包为最终PNG扫描行(Indexed 1/2/4/8、Gray 1/2/4/8或真彩)
// 入参: dst 输出紧凑扫描行, idxRow 1B索引行, remap 256项映射表, colors 256色表, scan 目标无损格式
func packProbeRowToScan(dst, idxRow []byte, remap *[256]byte, colors *[256]pngPalEntry, scan *pngScanResult) {
	n := len(idxRow)
	switch scan.colorType {
	case 3:
		switch scan.bitDepth {
		case 1:
			di := 0
			var acc byte
			shift := uint(7)
			for i := range n {
				acc |= remap[idxRow[i]] << shift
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
			i := 0
			for ; i+4 <= n; i += 4 {
				dst[di] = remap[idxRow[i]]<<6 | remap[idxRow[i+1]]<<4 | remap[idxRow[i+2]]<<2 | remap[idxRow[i+3]]
				di++
			}
			if i < n {
				var acc byte
				shift := uint(6)
				for ; i < n; i++ {
					acc |= remap[idxRow[i]] << shift
					shift -= 2
				}
				dst[di] = acc
			}
		case 4:
			di := 0
			i := 0
			for ; i+2 <= n; i += 2 {
				dst[di] = remap[idxRow[i]]<<4 | remap[idxRow[i+1]]
				di++
			}
			if i < n {
				dst[di] = remap[idxRow[i]] << 4
			}
		default:
			i := 0
			for ; i+8 <= n; i += 8 {
				dst[i] = remap[idxRow[i]]
				dst[i+1] = remap[idxRow[i+1]]
				dst[i+2] = remap[idxRow[i+2]]
				dst[i+3] = remap[idxRow[i+3]]
				dst[i+4] = remap[idxRow[i+4]]
				dst[i+5] = remap[idxRow[i+5]]
				dst[i+6] = remap[idxRow[i+6]]
				dst[i+7] = remap[idxRow[i+7]]
			}
			for ; i < n; i++ {
				dst[i] = remap[idxRow[i]]
			}
		}
	case 0:
		switch scan.bitDepth {
		case 1:
			di := 0
			var acc byte
			shift := uint(7)
			for i := range n {
				acc |= (remap[idxRow[i]] >> 7) << shift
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
			for i := range n {
				acc |= (remap[idxRow[i]] >> 6) << shift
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
			i := 0
			for ; i+2 <= n; i += 2 {
				dst[di] = (remap[idxRow[i]] & 0xF0) | (remap[idxRow[i+1]] >> 4)
				di++
			}
			if i < n {
				dst[di] = remap[idxRow[i]] & 0xF0
			}
		default:
			i := 0
			for ; i+8 <= n; i += 8 {
				dst[i] = remap[idxRow[i]]
				dst[i+1] = remap[idxRow[i+1]]
				dst[i+2] = remap[idxRow[i+2]]
				dst[i+3] = remap[idxRow[i+3]]
				dst[i+4] = remap[idxRow[i+4]]
				dst[i+5] = remap[idxRow[i+5]]
				dst[i+6] = remap[idxRow[i+6]]
				dst[i+7] = remap[idxRow[i+7]]
			}
			for ; i < n; i++ {
				dst[i] = remap[idxRow[i]]
			}
		}
	default:
		unpackProbeRowToTarget(dst, idxRow, colors, scan.colorType)
	}
}

// encodePNGIndexedBands 将1B/px流式探测得到的有序条带直接编码输出为无损PNG，Workers<=1或非重复行字节<512KB时共享单连续32KB字典，多核采用边界一次预滤波共享窗口消除重复计算
// 入参: ctx 取消Context, w 目标输出流, bands 有序1B探测条带, width 图像宽度, height 图像高度, scan 最终无损格式与调色板, remap 256项映射表, colors 256色表, pngOpts PNG编码选项, pngWorkers 并发度
// 返回: error 编码或写入错误
func encodePNGIndexedBands(ctx context.Context, w io.Writer, bands []pngProbeBand, width, height int, scan *pngScanResult, remap *[256]byte, colors *[256]pngPalEntry, pngOpts PNGEncodeOptions, pngWorkers int) error {
	bitDepth := scan.bitDepth
	if bitDepth == 0 {
		bitDepth = 8
	}
	colorType := scan.colorType
	bpp := scan.bpp
	rowLen := width * bpp
	if bitDepth < 8 {
		rowLen = (width*int(bitDepth) + 7) / 8
	}
	level := normalizePNGLevel(pngOpts.CompressionLevel)
	if err := writePNGSignatureAndIHDR(w, width, height, bitDepth, colorType, pngOpts.TextChunks); err != nil {
		return err
	}
	if colorType == 3 {
		if err := writePNGChunk(w, "PLTE", scan.palRGB[:scan.palCount*3]); err != nil {
			return err
		}
		if scan.trnsCount > 0 {
			if err := writePNGChunk(w, "tRNS", scan.palAlpha[:scan.trnsCount]); err != nil {
				return err
			}
		}
	}
	iw := acquirePNGIDATWriter(w)
	defer releasePNGIDATWriter(iw)
	zlibHdr := pngZlibHeader(level)
	if _, err := iw.Write(zlibHdr[:]); err != nil {
		return err
	}
	var uniqueRows int64
	for bi := range bands {
		uniqueRows += int64(len(bands[bi].rows))
	}
	uniqueRaw := uniqueRows * int64(rowLen+1)
	if pngWorkers <= 1 || len(bands) <= 1 || uniqueRaw < (512<<10) {
		st := pngOpts.Encoder.acquire(level, iw)
		defer pngOpts.Encoder.release(st)
		st.ensureWorkBuffers(rowLen, level, true)
		st.fw.setRowStride(rowLen + 1)
		raw := st.raw[:rowLen]
		prev := st.prev[:rowLen]
		hasPrev := false
		prevFilter := pngFilterNonePrev
		adler := uint32(1)
		for bi := range bands {
			pb := &bands[bi]
			rowIdx := 0
			for y := range pb.height {
				if y&63 == 0 {
					if err := ctx.Err(); err != nil {
						return err
					}
				}
				if pb.same[y] && hasPrev && level != 0 {
					if err := st.fw.writeZeroUpRow(rowLen); err != nil {
						return err
					}
					adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
					prevFilter = 2
					continue
				}
				if !pb.same[y] {
					packProbeRowToScan(raw, pb.rows[rowIdx], remap, colors, scan)
					rowIdx++
				} else {
					copy(raw, prev)
				}
				var pSlice []byte
				if hasPrev {
					pSlice = prev
				}
				var err error
				adler, err = filterAndWritePNGRow(st.fw, adler, raw, pSlice, &st.cand, bpp, colorType, bitDepth, level, &prevFilter)
				if err != nil {
					return err
				}
				raw, prev = prev, raw
				hasPrev = true
			}
		}
		st.raw, st.prev = raw, prev
		if err := st.fw.close(); err != nil {
			return err
		}
		var adlerBuf [4]byte
		binary.BigEndian.PutUint32(adlerBuf[:], adler)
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
	nWorkers := min(pngWorkers, min(len(bands), max(2, int(uniqueRaw/(256<<10)))))
	type stripeRange struct {
		b0, b1 int
	}
	ranges := make([]stripeRange, 0, nWorkers)
	for wi := range nWorkers {
		b0 := wi * len(bands) / nWorkers
		b1 := (wi + 1) * len(bands) / nWorkers
		if b0 < b1 {
			ranges = append(ranges, stripeRange{b0: b0, b1: b1})
		}
	}
	nStripes := len(ranges)
	type bandOut struct {
		state  *pngStripeState
		adler  uint32
		rawLen int64
		err    error
	}
	results := make([]bandOut, nStripes)
	warmTargetRows := min(max(1, (pngFlateWindowSize+rowLen)/(rowLen+1)), 128)
	bandLastIdxRow := make([][]byte, len(bands))
	var curLastIdx []byte
	for i := range bands {
		if n := len(bands[i].rows); n > 0 {
			curLastIdx = bands[i].rows[n-1]
		}
		bandLastIdxRow[i] = curLastIdx
	}
	var warmBounds []*pngSharedWarm
	if level != 0 && nStripes > 1 {
		warmBounds = make([]*pngSharedWarm, nStripes-1)
		for si := range nStripes - 1 {
			lastBIdx := ranges[si].b1 - 1
			lastB := &bands[lastBIdx]
			wRows := min(lastB.height, warmTargetRows)
			var prevIdx []byte
			if lastBIdx > 0 {
				prevIdx = bandLastIdxRow[lastBIdx-1]
			}
			warmBounds[si] = buildPNGSharedWarmProbe(pngOpts.Encoder, lastB, lastB.height-wRows, wRows, prevIdx, colors, remap, width, scan, level)
		}
	}
	var wg sync.WaitGroup
	for si, rg := range ranges {
		var inW, outW *pngSharedWarm
		if warmBounds != nil {
			if si > 0 {
				inW = warmBounds[si-1]
			}
			if si < nStripes-1 {
				outW = warmBounds[si]
			}
		}
		wg.Add(1)
		go func(idx, b0, b1 int, iwW, owW *pngSharedWarm, last bool) {
			defer wg.Done()
			st := pngOpts.Encoder.acquire(level, nil)
			st.fw.setRowStride(rowLen + 1)
			st.ensureWorkBuffers(rowLen, level, true)
			raw := st.raw[:rowLen]
			prev := st.prev[:rowLen]
			hasPrev := false
			prevFilter := pngFilterNonePrev
			if iwW != nil {
				if level != 0 && len(iwW.filtered) > 0 {
					st.fw.presetWindow(iwW.filtered)
				}
				if len(iwW.lastPacked) == rowLen {
					copy(prev, iwW.lastPacked)
					hasPrev = true
				}
				prevFilter = iwW.lastFilter
				iwW.release()
			} else if b0 > 0 && bandLastIdxRow[b0-1] != nil {
				packProbeRowToScan(prev, bandLastIdxRow[b0-1], remap, colors, scan)
				hasPrev = true
			}
			adler := uint32(1)
			var rawBytes int64
			for bi := b0; bi < b1; bi++ {
				pb := &bands[bi]
				limitY := pb.height
				if bi == b1-1 && owW != nil {
					limitY -= owW.rows
				}
				rIdx := 0
				for y := range limitY {
					if y&63 == 0 {
						if err := ctx.Err(); err != nil {
							owW.release()
							results[idx] = bandOut{state: st, err: err}
							return
						}
					}
					if pb.same[y] && hasPrev && level != 0 {
						if err := st.fw.writeZeroUpRow(rowLen); err != nil {
							owW.release()
							results[idx] = bandOut{state: st, err: err}
							return
						}
						adler = pngAdler32UpdateZeroUpRow(adler, rowLen)
						rawBytes += int64(rowLen + 1)
						prevFilter = 2
						continue
					}
					if !pb.same[y] {
						packProbeRowToScan(raw, pb.rows[rIdx], remap, colors, scan)
						rIdx++
					} else {
						copy(raw, prev)
					}
					var pSlice []byte
					if hasPrev {
						pSlice = prev
					}
					var err error
					adler, err = filterAndWritePNGRow(st.fw, adler, raw, pSlice, &st.cand, bpp, colorType, bitDepth, level, &prevFilter)
					if err != nil {
						owW.release()
						results[idx] = bandOut{state: st, err: err}
						return
					}
					rawBytes += int64(rowLen + 1)
					raw, prev = prev, raw
					hasPrev = true
				}
			}
			if owW != nil {
				if len(owW.filtered) > 0 {
					if _, err := st.fw.write(owW.filtered); err != nil {
						owW.release()
						results[idx] = bandOut{state: st, err: err}
						return
					}
					adler = pngAdler32Combine(adler, owW.adler, int64(len(owW.filtered)))
					rawBytes += int64(len(owW.filtered))
				}
				owW.release()
			}
			st.raw, st.prev = raw, prev
			tb, tn, err := st.fw.finishBlock(last)
			if err != nil {
				results[idx] = bandOut{state: st, err: err}
				return
			}
			st.tailByte = tb
			st.tailBits = tn
			st.usedStored = st.fw.usedStored
			results[idx] = bandOut{state: st, adler: adler, rawLen: rawBytes}
		}(si, rg.b0, rg.b1, inW, outW, si == nStripes-1)
	}
	wg.Wait()
	var combinedAdler uint32
	var writeErr error
	stitch := pngBitStitcher{dst: iw}
	for i := range results {
		res := &results[i]
		if writeErr == nil {
			if res.err != nil {
				writeErr = res.err
			} else if err := stitch.append(res.state.buf.Bytes(), res.state.tailByte, res.state.tailBits, res.state.usedStored); err != nil {
				writeErr = err
			} else if i == 0 {
				combinedAdler = res.adler
			} else {
				combinedAdler = pngAdler32Combine(combinedAdler, res.adler, res.rawLen)
			}
		}
		pngOpts.Encoder.release(res.state)
	}
	if writeErr == nil {
		writeErr = stitch.finish()
	}
	if writeErr != nil {
		return writeErr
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

// RowBytes 返回当前流式PNG编码器单行紧凑像素数据的精确字节长度
// 返回: int 单行紧凑字节数
func (e *PNGStreamEncoder) RowBytes() int {
	if e == nil {
		return 0
	}
	return e.rowLen
}

// WritePackedRow 直接将单行已按目标ColorType与BitDepth打包的紧凑源字节流式写入PNG
// 入参: row 单行紧凑源字节（长度不少于RowBytes()）
// 返回: error 编码或写入错误
func (e *PNGStreamEncoder) WritePackedRow(row []byte) error {
	if e == nil || e.closed || len(row) < e.rowLen {
		return ErrInvalid
	}
	return e.WritePackedRows(context.Background(), row[:e.rowLen], e.rowLen, 1)
}

// WritePackedRows 直接将连续多行已按目标ColorType与BitDepth打包的紧凑源字节流式写入PNG
// 入参: ctx 取消Context, src 源字节切片, stride 行字节跨度, rows 行数
// 返回: error 编码、写入或取消错误
func (e *PNGStreamEncoder) WritePackedRows(ctx context.Context, src []byte, stride, rows int) error {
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
	if e.writtenY+rows > e.height || !validImagePixBuffer(src, 0, stride, e.rowLen, rows) {
		return ErrInvalid
	}
	st := e.st
	var prev []byte
	if e.hasPrev {
		prev = st.prev[:e.rowLen]
	}
	for y := range rows {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				e.err = err
				return err
			}
		}
		cur := src[y*stride : y*stride+e.rowLen]
		if e.hasPrev && bytes.Equal(cur, prev) {
			if err := st.fw.writeZeroUpRow(e.rowLen); err != nil {
				e.err = err
				return err
			}
			e.adler = pngAdler32UpdateZeroUpRow(e.adler, e.rowLen)
			e.writtenY++
			e.prevFilter = 2
			prev = cur
			continue
		}
		if err := e.emitPackedRow(cur, prev); err != nil {
			return err
		}
		prev = cur
		e.hasPrev = true
		e.writtenY++
	}
	if e.writtenY < e.height {
		copy(st.prev[:e.rowLen], src[(rows-1)*stride:(rows-1)*stride+e.rowLen])
	}
	e.hasPrevSrc = false
	return nil
}

// WriteRGBRows 直接将紧凑3字节RGB24像素行流式滤波压缩写入PNG，免去4B RGBA中转
// 入参: ctx 取消Context, src RGB24像素切片, stride 行字节跨度, rows 行数
// 返回: error 编码、写入或取消错误
func (e *PNGStreamEncoder) WriteRGBRows(ctx context.Context, src []byte, stride, rows int) error {
	if e == nil || e.colorType != 2 || e.bitDepth != 8 {
		return ErrInvalid
	}
	return e.WritePackedRows(ctx, src, stride, rows)
}

// WriteSurfaceBand 将单个水平条带Surface顺序编码写入PNG流
// 入参: ctx 取消Context, band 水平条带像素表面
// 返回: error 编码、写入或取消错误
func (e *PNGStreamEncoder) WriteSurfaceBand(ctx context.Context, band *Surface) error {
	if e == nil || e.closed || band == nil || !band.valid() || band.Width != e.width {
		return ErrInvalid
	}
	if band.Format == PixelRGBA8Premul && e.bitDepth == 8 && e.colorType != 3 {
		return e.WriteRGBARows(ctx, band.Data, band.Stride, band.Height, true)
	}
	if band.Format == PixelGray8 && e.colorType == 0 && e.bitDepth == 8 {
		return e.WritePackedRows(ctx, band.Data, band.Stride, band.Height)
	}
	if e.bitDepth != 8 || e.colorType == 3 {
		return ErrInvalid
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

// WriteRGBARows 将连续8位RGBA或NRGBA像素行流式打包、滤波并压缩写入PNG流
// 入参: ctx 取消Context, pix 像素缓冲起始切片, stride 行字节跨度, rows 行数, premul 源像素是否为预乘Alpha
// 返回: error 编码、写入或取消错误
func (e *PNGStreamEncoder) WriteRGBARows(ctx context.Context, pix []byte, stride, rows int, premul bool) error {
	if e == nil || e.closed || rows < 0 || e.bitDepth != 8 || e.colorType == 3 {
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
	var prevSrc []byte
	if e.hasPrev && e.hasPrevSrc && e.prevSrcPremul == premul && len(e.prevSrcRow) >= srcRowBytes {
		prevSrc = e.prevSrcRow[:srcRowBytes]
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
		if prevSrc != nil && bytes.Equal(curSrc, prevSrc) {
			if err := st.fw.writeZeroUpRow(e.rowLen); err != nil {
				e.err = err
				return err
			}
			e.adler = pngAdler32UpdateZeroUpRow(e.adler, e.rowLen)
			e.writtenY++
			e.prevFilter = 2
			prevSrc = curSrc
			continue
		}
		packPNGRow(raw, curSrc, e.colorType, e.bitDepth, premul, nil)
		if err := e.emitPackedRow(raw, prev); err != nil {
			return err
		}
		raw, prev = prev, raw
		prevSrc = curSrc
		e.hasPrev = true
		e.writtenY++
	}
	st.raw, st.prev = raw, prev
	if e.writtenY < e.height {
		if cap(e.prevSrcRow) < srcRowBytes {
			e.prevSrcRow = make([]byte, srcRowBytes)
		} else {
			e.prevSrcRow = e.prevSrcRow[:srcRowBytes]
		}
		copy(e.prevSrcRow, pix[(rows-1)*stride:(rows-1)*stride+srcRowBytes])
		e.hasPrevSrc = true
		e.prevSrcPremul = premul
	} else {
		e.hasPrevSrc = false
	}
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

// acquireScratch 仅借用条带行缓冲与5路滤波候选缓冲而不借出FlateWriter，消除边界预滤波的压缩器分配开销
// 返回: *pngStripeState 仅含行缓冲的条带状态
func (e *PNGEncoder) acquireScratch() *pngStripeState {
	var st *pngStripeState
	if e != nil {
		e.mu.Lock()
		if n := len(e.slots); n > 0 {
			st = e.slots[n-1]
			e.slots[n-1] = nil
			e.slots = e.slots[:n-1]
		}
		e.mu.Unlock()
	}
	if st == nil {
		if v := pngStripePool.Get(); v != nil {
			st = v.(*pngStripeState)
		}
	}
	if st == nil {
		st = &pngStripeState{}
	}
	st.preset = st.preset[:0]
	return st
}

// acquire 从编码器有界热槽或sync.Pool借用条带工作状态并绑定目标流与压缩级别
// 入参: level 压缩级别, dst 压缩器输出目标（为nil时写入st.buf）
// 返回: *pngStripeState 条带状态
func (e *PNGEncoder) acquire(level int, dst io.Writer) *pngStripeState {
	st := e.acquireScratch()
	st.buf.Reset()
	st.tailByte = 0
	st.tailBits = 0
	st.usedStored = false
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

// release 归还条带工作状态，始终将FlateWriter退回全局池，<=512KiB可进热槽，<=4MiB经sync.Pool跨页复用并由GC自动回收，>4MiB直接释放
// 入参: st 条带状态
func (e *PNGEncoder) release(st *pngStripeState) {
	if st == nil {
		return
	}
	if st.fw != nil {
		releasePNGFlateWriter(st.fw)
		st.fw = nil
	}
	bufCap := st.buf.Cap()
	if bufCap > pngEncoderMaxPoolOutCap {
		st.buf = bytes.Buffer{}
		bufCap = 0
	} else {
		st.buf.Reset()
	}
	if cap(st.raw) > pngEncoderMaxRowCap {
		st.raw = nil
	}
	if cap(st.prev) > pngEncoderMaxRowCap {
		st.prev = nil
	}
	if cap(st.preset) > pngFlateWindowSize {
		st.preset = nil
	} else {
		st.preset = st.preset[:0]
	}
	for i := range st.cand {
		if cap(st.cand[i]) > pngEncoderMaxRowCap {
			st.cand[i] = nil
		}
	}
	if e != nil && bufCap <= pngEncoderMaxHotOutCap {
		e.mu.Lock()
		if len(e.slots) < pngEncoderMaxSlots {
			e.slots = append(e.slots, st)
			e.mu.Unlock()
			return
		}
		e.mu.Unlock()
	}
	pngStripePool.Put(st)
}

// ensureWorkBuffers 按目标模式与压缩级别按需确保行缓冲与5路滤波候选缓冲
// 入参: rowLen 每行原始像素字节数, level 压缩级别, needPack 是否需要中间打包行缓冲
func (st *pngStripeState) ensureWorkBuffers(rowLen, level int, needPack bool) {
	if needPack {
		if cap(st.raw) < rowLen {
			st.raw = make([]byte, rowLen)
		}
		if cap(st.prev) < rowLen {
			st.prev = make([]byte, rowLen)
		}
	}
	needCand := rowLen + 1
	candCount := 1
	if level >= 2 {
		candCount = 5
	}
	for i := range candCount {
		if cap(st.cand[i]) < needCand {
			st.cand[i] = make([]byte, needCand)
		}
	}
}

// allocRow 从64KB池化块Arena紧密分配单行width字节的1B索引切片，超64KB超宽行直接分配独立切片
// 入参: width 行像素宽度
// 返回: []byte 长度为width的索引切片
func (a *pngProbeArena) allocRow(width int) []byte {
	a.used += int64(width)
	if width > 64<<10 {
		return make([]byte, width)
	}
	if a.curChunk == nil || a.curOff+width > 64<<10 {
		var c *[64 << 10]byte
		if v := pngProbeChunkPool.Get(); v != nil {
			c = v.(*[64 << 10]byte)
		} else {
			c = new([64 << 10]byte)
		}
		if a.chunks == nil {
			a.chunks = a.chunkArr[:0]
		}
		a.chunks = append(a.chunks, c)
		a.curChunk = c
		a.curOff = 0
	}
	row := a.curChunk[a.curOff : a.curOff+width]
	a.curOff += width
	return row
}

// release 将全部64KB分块归还对象池并清空引用
func (a *pngProbeArena) release() {
	for i, c := range a.chunks {
		if c != nil {
			pngProbeChunkPool.Put(c)
			a.chunks[i] = nil
		}
	}
	a.chunks = nil
	a.curChunk = nil
	a.curOff = 0
	a.used = 0
}

// writeProbedBand 将已探测的1B/px索引条带无损解包并保留sameRows全白行快跳直接写入单核流式编码器
// 入参: ctx 取消Context, pb 探测条带, colors 探测色表, width 图像宽度
// 返回: error 编码或写入错误
func (e *PNGStreamEncoder) writeProbedBand(ctx context.Context, pb *pngProbeBand, colors *[256]pngPalEntry, width int) error {
	if e == nil || e.closed || pb == nil {
		return ErrInvalid
	}
	if e.err != nil {
		return e.err
	}
	st := e.st
	raw := st.raw[:e.rowLen]
	prev := st.prev[:e.rowLen]
	rowIdx := 0
	var lastIdxRow []byte
	for y := range pb.height {
		if y&31 == 0 {
			if err := ctx.Err(); err != nil {
				e.err = err
				return err
			}
		}
		if pb.same[y] && e.hasPrev && e.level != 0 {
			if err := st.fw.writeZeroUpRow(e.rowLen); err != nil {
				e.err = err
				return err
			}
			e.adler = pngAdler32UpdateZeroUpRow(e.adler, e.rowLen)
			e.writtenY++
			e.prevFilter = 2
			continue
		}
		var idxRow []byte
		if !pb.same[y] {
			idxRow = pb.rows[rowIdx]
			rowIdx++
			lastIdxRow = idxRow
		} else {
			idxRow = lastIdxRow
		}
		unpackProbeRowToTarget(raw, idxRow, colors, e.colorType)
		if err := e.emitPackedRow(raw, prev); err != nil {
			return err
		}
		raw, prev = prev, raw
		e.hasPrev = true
		e.writtenY++
	}
	st.raw, st.prev = raw, prev
	e.hasPrevSrc = false
	return nil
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

// emitPackedRow 对单行已打包像素优先直写压缩窗口执行SIMD滤波与Adler-32更新
// 入参: raw 当前打包行, prev 上一打包行
// 返回: error 写入错误
func (e *PNGStreamEncoder) emitPackedRow(raw, prev []byte) error {
	st := e.st
	var pSlice []byte
	if e.hasPrev {
		pSlice = prev
	}
	adler, err := filterAndWritePNGRow(st.fw, e.adler, raw, pSlice, &st.cand, e.bpp, e.colorType, e.bitDepth, e.level, &e.prevFilter)
	e.adler = adler
	if err != nil {
		e.err = err
		return err
	}
	return nil
}

// init 初始化增量PNG无损像素探测器
// 入参: premul 源像素是否为预乘RGBA, knownOpaque 是否已知全不透明
func (sc *pngStreamScanner) init(premul, knownOpaque bool) {
	sc.premul = premul
	sc.knownOpaque = knownOpaque
	sc.opaque = true
	sc.gray = true
	sc.gray1 = true
	sc.gray2 = true
	sc.gray4 = true
	sc.tooMany = false
	sc.palCount = 0
	sc.lastRaw = 0
	sc.lastPair = 0
	sc.lastIdx = -1
	sc.hasLast = false
	clear(sc.vals[:])
}

// mergeFrom 将分块子扫描器的透明、灰度与调色板状态无损归并至主扫描器，遇非灰度且色数>256返回true
// 入参: other 已完成的子扫描器
// 返回: bool 是否触发非灰度超256色早退
func (sc *pngStreamScanner) mergeFrom(other *pngStreamScanner) bool {
	if !other.opaque {
		sc.opaque = false
	}
	if !other.gray {
		sc.gray = false
	}
	if !other.gray1 {
		sc.gray1 = false
	}
	if !other.gray2 {
		sc.gray2 = false
	}
	if !other.gray4 {
		sc.gray4 = false
	}
	if !sc.tooMany {
		if other.tooMany {
			sc.tooMany = true
		} else {
			for i := range other.palCount {
				ent := other.colors[i]
				key := ent.color
				slot := ((key * 0x9e3779b1) >> 23) & pngPalHashMask
				for {
					v := sc.vals[slot]
					if v == 0 {
						if sc.palCount >= 256 {
							sc.tooMany = true
						} else {
							sc.colors[sc.palCount] = ent
							sc.palCount++
							sc.vals[slot] = uint16(sc.palCount)
							sc.keys[slot] = key
						}
						break
					}
					if sc.keys[slot] == key {
						sc.colors[v-1].freq += ent.freq
						break
					}
					slot = (slot + 1) & pngPalHashMask
				}
				if sc.tooMany {
					break
				}
			}
		}
	}
	return !sc.gray && sc.tooMany
}

// scanRowsRange 扫描条带内[y0,y1)行区间，同步记录sameRows相邻行相等标记并响应原子早退信号
// 入参: pix 条带像素切片, width 宽度, stride 行字节跨度, y0 起始行, y1 结束行, initPrevRow y0前一行切片(可nil), sameRows 输出相邻行相等切片(可nil), aborted 共享早退标记(可nil)
// 返回: bool 是否触发早退
func (sc *pngStreamScanner) scanRowsRange(pix []byte, width, stride, y0, y1 int, initPrevRow []byte, sameRows []bool, aborted *atomic.Bool) bool {
	if !sc.gray && sc.tooMany {
		return true
	}
	rowBytes := width * 4
	opaque := sc.opaque
	gray := sc.gray
	gray1, gray2, gray4 := sc.gray1, sc.gray2, sc.gray4
	tooMany := sc.tooMany
	palCount := sc.palCount
	lastRaw := sc.lastRaw
	lastPair := sc.lastPair
	lastIdx := sc.lastIdx
	hasLast := sc.hasLast
	premul := sc.premul
	knownOpaque := sc.knownOpaque
	prevRow := initPrevRow
	hasPrevRow := len(prevRow) == rowBytes
	for y := y0; y < y1; y++ {
		if aborted != nil && (y-y0)&15 == 0 && aborted.Load() {
			return true
		}
		row := pix[y*stride : y*stride+rowBytes]
		if hasPrevRow && bytes.Equal(row, prevRow) {
			if sameRows != nil {
				sameRows[y] = true
			}
			continue
		}
		if sameRows != nil {
			sameRows[y] = false
		}
		prevRow = row
		hasPrevRow = true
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
					sc.colors[lastIdx].freq += uint32((i - runStart) >> 2)
				}
				if i >= rowBytes {
					break
				}
			}
			raw := binary.LittleEndian.Uint32(row[i:])
			i += 4
			if hasLast && raw == lastRaw {
				if lastIdx >= 0 && !tooMany {
					sc.colors[lastIdx].freq++
				}
				continue
			}
			lastRaw = raw
			lastPair = uint64(raw) | uint64(raw)<<32
			hasLast = true
			var key uint32
			if raw >= 0xFF000000 {
				key = raw
			} else if !premul {
				if !knownOpaque {
					opaque = false
				}
				key = raw
			} else {
				opaque = false
				key = pngUnpremulKey(byte(raw), byte(raw>>8), byte(raw>>16), byte(raw>>24), true)
			}
			if gray {
				if (key^(key>>8))&0xFFFF != 0 {
					gray = false
				} else {
					r := byte(key)
					if gray1 && r != 0 && r != 255 {
						gray1 = false
					}
					if gray2 && (r&3)*0x55 != r {
						gray2 = false
					}
					if gray4 && (r>>4)*17 != r {
						gray4 = false
					}
				}
			}
			if !tooMany {
				slot := ((key * 0x9e3779b1) >> 23) & pngPalHashMask
				for {
					v := sc.vals[slot]
					if v == 0 {
						if palCount >= 256 {
							tooMany = true
							lastIdx = -1
						} else {
							sc.colors[palCount] = pngPalEntry{color: key, freq: 1}
							lastIdx = palCount
							palCount++
							sc.vals[slot] = uint16(palCount)
							sc.keys[slot] = key
						}
						break
					}
					if sc.keys[slot] == key {
						idx := int(v - 1)
						sc.colors[idx].freq++
						lastIdx = idx
						break
					}
					slot = (slot + 1) & pngPalHashMask
				}
			}
			if !gray && tooMany {
				if aborted != nil {
					aborted.Store(true)
				}
				sc.opaque = opaque
				sc.gray = false
				sc.gray1, sc.gray2, sc.gray4 = gray1, gray2, gray4
				sc.tooMany = true
				sc.palCount = palCount
				sc.lastRaw, sc.lastPair, sc.lastIdx, sc.hasLast = lastRaw, lastPair, lastIdx, hasLast
				return true
			}
		}
	}
	sc.opaque = opaque
	sc.gray = gray
	sc.gray1, sc.gray2, sc.gray4 = gray1, gray2, gray4
	sc.tooMany = tooMany
	sc.palCount = palCount
	sc.lastRaw, sc.lastPair, sc.lastIdx, sc.hasLast = lastRaw, lastPair, lastIdx, hasLast
	return false
}

// scanBandSame 按并发度并行扫描单个RGBA/NRGBA条带并输出每行与前一行相等标记，避免编码期重复memeq遍历
// 入参: pix 条带像素切片, width 宽度, height 行数, stride 行字节跨度, prevTailRow 上一条带末行切片(可nil), sameRows 输出相邻行相等切片, workers 并发扫描度
// 返回: bool 是否早退(非灰度且色数超256)
func (sc *pngStreamScanner) scanBandSame(pix []byte, width, height, stride int, prevTailRow []byte, sameRows []bool, workers int) bool {
	if !sc.gray && sc.tooMany {
		return true
	}
	if height <= 0 {
		return false
	}
	if workers <= 1 || height < 128 || width < 256 {
		return sc.scanRowsRange(pix, width, stride, 0, height, prevTailRow, sameRows, nil)
	}
	chunks := min(workers, height/64)
	if chunks <= 1 {
		return sc.scanRowsRange(pix, width, stride, 0, height, prevTailRow, sameRows, nil)
	}
	subsBuf := acquirePNGScanSubs(chunks)
	defer releasePNGScanSubs(subsBuf)
	subs := subsBuf.subs
	var aborted atomic.Bool
	var wg sync.WaitGroup
	rowBytes := width * 4
	wg.Add(chunks)
	for k := range chunks {
		y0 := k * height / chunks
		y1 := (k + 1) * height / chunks
		var initPrev []byte
		if y0 == 0 {
			initPrev = prevTailRow
		} else {
			initPrev = pix[(y0-1)*stride : (y0-1)*stride+rowBytes]
		}
		subs[k].init(sc.premul, sc.knownOpaque)
		go func(idx, sy0, sy1 int, pRow []byte) {
			defer wg.Done()
			subs[idx].scanRowsRange(pix, width, stride, sy0, sy1, pRow, sameRows, &aborted)
		}(k, y0, y1, initPrev)
	}
	wg.Wait()
	if aborted.Load() {
		for k := range chunks {
			if !subs[k].opaque {
				sc.opaque = false
			}
		}
		sc.gray = false
		sc.tooMany = true
		return true
	}
	for k := range chunks {
		if sc.mergeFrom(&subs[k]) {
			return true
		}
	}
	return false
}

// scanBandToArena 单遍增量扫描条带像素并将非重复行紧凑写入64KB池化块Arena，超256色、超探测预算或确定退化为Gray8时立即早退
// 入参: pix 条带像素切片, width 宽度, height 行数, stride 行字节跨度, prevTailRow 上一条带末行切片(可nil), sameRows 输出相邻行相等切片, arena 64KB分块索引仓库, rowsBuf 行切片复用输出, knownGray 是否已知静态灰度, probeLimit 探测字节上限(<=0表示无硬上限)
// 返回: [][]byte 非重复行1B索引切片列表, bool 是否触发早退
func (sc *pngStreamScanner) scanBandToArena(pix []byte, width, height, stride int, prevTailRow []byte, sameRows []bool, arena *pngProbeArena, rowsBuf [][]byte, knownGray bool, probeLimit int64) ([][]byte, bool) {
	if sc.tooMany {
		return rowsBuf, true
	}
	if height <= 0 {
		return rowsBuf, false
	}
	rowBytes := width * 4
	opaque := sc.opaque
	gray := sc.gray
	gray1, gray2, gray4 := sc.gray1, sc.gray2, sc.gray4
	palCount := sc.palCount
	lastRaw := sc.lastRaw
	lastPair := sc.lastPair
	lastIdx := sc.lastIdx
	hasLast := sc.hasLast
	premul := sc.premul
	knownOpaque := sc.knownOpaque
	var fill4 uint32
	var fill8 uint64
	if hasLast && lastIdx >= 0 {
		fill4 = uint32(lastIdx) * 0x01010101
		fill8 = uint64(fill4) | uint64(fill4)<<32
	}
	prevRow := prevTailRow
	hasPrevRow := len(prevRow) == rowBytes
	for y := range height {
		row := pix[y*stride : y*stride+rowBytes]
		if hasPrevRow && bytes.Equal(row, prevRow) {
			sameRows[y] = true
			continue
		}
		sameRows[y] = false
		prevRow = row
		hasPrevRow = true
		if probeLimit > 0 && arena.used+int64(width) > probeLimit {
			sc.opaque = opaque
			sc.gray = gray
			sc.gray1, sc.gray2, sc.gray4 = gray1, gray2, gray4
			sc.palCount = palCount
			sc.lastRaw, sc.lastPair, sc.lastIdx, sc.hasLast = lastRaw, lastPair, lastIdx, hasLast
			return rowsBuf, true
		}
		if width >= 4 && isSolidPNGRow(row, 4) {
			raw := binary.LittleEndian.Uint32(row)
			if hasLast && lastIdx >= 0 && raw == lastRaw {
				sc.colors[lastIdx].freq += uint32(width)
			} else {
				lastRaw = raw
				lastPair = uint64(raw) | uint64(raw)<<32
				hasLast = true
				var key uint32
				if raw >= 0xFF000000 {
					key = raw
				} else if !premul {
					if !knownOpaque {
						opaque = false
					}
					key = raw
				} else {
					opaque = false
					key = pngUnpremulKey(byte(raw), byte(raw>>8), byte(raw>>16), byte(raw>>24), true)
				}
				if gray {
					if (key^(key>>8))&0xFFFF != 0 {
						gray = false
					} else {
						r := byte(key)
						if gray1 && r != 0 && r != 255 {
							gray1 = false
						}
						if gray2 && (r&3)*0x55 != r {
							gray2 = false
						}
						if gray4 && (r>>4)*17 != r {
							gray4 = false
						}
					}
				}
				slot := ((key * 0x9e3779b1) >> 23) & pngPalHashMask
				for {
					v := sc.vals[slot]
					if v == 0 {
						if palCount >= 256 {
							sc.opaque = opaque
							sc.gray = gray
							sc.gray1, sc.gray2, sc.gray4 = gray1, gray2, gray4
							sc.tooMany = true
							sc.palCount = palCount
							sc.lastRaw, sc.lastPair, sc.lastIdx, sc.hasLast = lastRaw, lastPair, -1, hasLast
							return rowsBuf, true
						}
						sc.colors[palCount] = pngPalEntry{color: key, freq: 1}
						lastIdx = palCount
						palCount++
						sc.vals[slot] = uint16(palCount)
						sc.keys[slot] = key
						break
					}
					if sc.keys[slot] == key {
						idx := int(v - 1)
						sc.colors[idx].freq++
						lastIdx = idx
						break
					}
					slot = (slot + 1) & pngPalHashMask
				}
				if knownGray && (opaque || knownOpaque) && !gray4 && palCount > 16 {
					sc.opaque = opaque
					sc.gray = gray
					sc.gray1, sc.gray2, sc.gray4 = gray1, gray2, gray4
					sc.palCount = palCount
					sc.lastRaw, sc.lastPair, sc.lastIdx, sc.hasLast = lastRaw, lastPair, lastIdx, hasLast
					return rowsBuf, true
				}
				sc.colors[lastIdx].freq += uint32(width - 1)
				fill4 = uint32(lastIdx) * 0x01010101
				fill8 = uint64(fill4) | uint64(fill4)<<32
			}
			dstRow := arena.allocRow(width)
			if lastIdx == 0 {
				clear(dstRow)
			} else {
				di := 0
				for ; di+64 <= width; di += 64 {
					d := dstRow[di : di+64]
					binary.LittleEndian.PutUint64(d[0:], fill8)
					binary.LittleEndian.PutUint64(d[8:], fill8)
					binary.LittleEndian.PutUint64(d[16:], fill8)
					binary.LittleEndian.PutUint64(d[24:], fill8)
					binary.LittleEndian.PutUint64(d[32:], fill8)
					binary.LittleEndian.PutUint64(d[40:], fill8)
					binary.LittleEndian.PutUint64(d[48:], fill8)
					binary.LittleEndian.PutUint64(d[56:], fill8)
				}
				for ; di+8 <= width; di += 8 {
					binary.LittleEndian.PutUint64(dstRow[di:], fill8)
				}
				bIdx := byte(lastIdx)
				for ; di < width; di++ {
					dstRow[di] = bIdx
				}
			}
			rowsBuf = append(rowsBuf, dstRow)
			continue
		}
		dstRow := arena.allocRow(width)
		di := 0
		for i := 0; i < rowBytes; {
			if hasLast && lastIdx >= 0 {
				runStart := i
				for i+128 <= rowBytes {
					r := row[i : i+128]
					if binary.LittleEndian.Uint64(r[0:]) != lastPair ||
						binary.LittleEndian.Uint64(r[8:]) != lastPair ||
						binary.LittleEndian.Uint64(r[16:]) != lastPair ||
						binary.LittleEndian.Uint64(r[24:]) != lastPair ||
						binary.LittleEndian.Uint64(r[32:]) != lastPair ||
						binary.LittleEndian.Uint64(r[40:]) != lastPair ||
						binary.LittleEndian.Uint64(r[48:]) != lastPair ||
						binary.LittleEndian.Uint64(r[56:]) != lastPair ||
						binary.LittleEndian.Uint64(r[64:]) != lastPair ||
						binary.LittleEndian.Uint64(r[72:]) != lastPair ||
						binary.LittleEndian.Uint64(r[80:]) != lastPair ||
						binary.LittleEndian.Uint64(r[88:]) != lastPair ||
						binary.LittleEndian.Uint64(r[96:]) != lastPair ||
						binary.LittleEndian.Uint64(r[104:]) != lastPair ||
						binary.LittleEndian.Uint64(r[112:]) != lastPair ||
						binary.LittleEndian.Uint64(r[120:]) != lastPair {
						break
					}
					d := dstRow[di : di+32]
					binary.LittleEndian.PutUint64(d[0:], fill8)
					binary.LittleEndian.PutUint64(d[8:], fill8)
					binary.LittleEndian.PutUint64(d[16:], fill8)
					binary.LittleEndian.PutUint64(d[24:], fill8)
					i += 128
					di += 32
				}
				for i+64 <= rowBytes {
					r := row[i : i+64]
					if binary.LittleEndian.Uint64(r[0:]) != lastPair ||
						binary.LittleEndian.Uint64(r[8:]) != lastPair ||
						binary.LittleEndian.Uint64(r[16:]) != lastPair ||
						binary.LittleEndian.Uint64(r[24:]) != lastPair ||
						binary.LittleEndian.Uint64(r[32:]) != lastPair ||
						binary.LittleEndian.Uint64(r[40:]) != lastPair ||
						binary.LittleEndian.Uint64(r[48:]) != lastPair ||
						binary.LittleEndian.Uint64(r[56:]) != lastPair {
						break
					}
					d := dstRow[di : di+16]
					binary.LittleEndian.PutUint64(d[0:], fill8)
					binary.LittleEndian.PutUint64(d[8:], fill8)
					i += 64
					di += 16
				}
				for i+32 <= rowBytes {
					r := row[i : i+32]
					if binary.LittleEndian.Uint64(r[0:]) != lastPair ||
						binary.LittleEndian.Uint64(r[8:]) != lastPair ||
						binary.LittleEndian.Uint64(r[16:]) != lastPair ||
						binary.LittleEndian.Uint64(r[24:]) != lastPair {
						break
					}
					binary.LittleEndian.PutUint64(dstRow[di:], fill8)
					i += 32
					di += 8
				}
				for i+16 <= rowBytes && binary.LittleEndian.Uint64(row[i:]) == lastPair && binary.LittleEndian.Uint64(row[i+8:]) == lastPair {
					binary.LittleEndian.PutUint32(dstRow[di:], fill4)
					i += 16
					di += 4
				}
				if i > runStart {
					sc.colors[lastIdx].freq += uint32((i - runStart) >> 2)
				}
				if i >= rowBytes {
					break
				}
			}
			raw := binary.LittleEndian.Uint32(row[i:])
			i += 4
			if hasLast && raw == lastRaw {
				sc.colors[lastIdx].freq++
				dstRow[di] = byte(lastIdx)
				di++
				continue
			}
			lastRaw = raw
			lastPair = uint64(raw) | uint64(raw)<<32
			hasLast = true
			var key uint32
			if raw >= 0xFF000000 {
				key = raw
			} else if !premul {
				if !knownOpaque {
					opaque = false
				}
				key = raw
			} else {
				opaque = false
				key = pngUnpremulKey(byte(raw), byte(raw>>8), byte(raw>>16), byte(raw>>24), true)
			}
			if gray {
				if (key^(key>>8))&0xFFFF != 0 {
					gray = false
				} else {
					r := byte(key)
					if gray1 && r != 0 && r != 255 {
						gray1 = false
					}
					if gray2 && (r&3)*0x55 != r {
						gray2 = false
					}
					if gray4 && (r>>4)*17 != r {
						gray4 = false
					}
				}
			}
			slot := ((key * 0x9e3779b1) >> 23) & pngPalHashMask
			for {
				v := sc.vals[slot]
				if v == 0 {
					if palCount >= 256 {
						sc.opaque = opaque
						sc.gray = gray
						sc.gray1, sc.gray2, sc.gray4 = gray1, gray2, gray4
						sc.tooMany = true
						sc.palCount = palCount
						sc.lastRaw, sc.lastPair, sc.lastIdx, sc.hasLast = lastRaw, lastPair, -1, hasLast
						return rowsBuf, true
					}
					sc.colors[palCount] = pngPalEntry{color: key, freq: 1}
					lastIdx = palCount
					palCount++
					sc.vals[slot] = uint16(palCount)
					sc.keys[slot] = key
					break
				}
				if sc.keys[slot] == key {
					idx := int(v - 1)
					sc.colors[idx].freq++
					lastIdx = idx
					break
				}
				slot = (slot + 1) & pngPalHashMask
			}
			if knownGray && (opaque || knownOpaque) && !gray4 && palCount > 16 {
				sc.opaque = opaque
				sc.gray = gray
				sc.gray1, sc.gray2, sc.gray4 = gray1, gray2, gray4
				sc.palCount = palCount
				sc.lastRaw, sc.lastPair, sc.lastIdx, sc.hasLast = lastRaw, lastPair, lastIdx, hasLast
				return rowsBuf, true
			}
			fill4 = uint32(lastIdx) * 0x01010101
			fill8 = uint64(fill4) | uint64(fill4)<<32
			dstRow[di] = byte(lastIdx)
			di++
		}
		rowsBuf = append(rowsBuf, dstRow)
	}
	sc.opaque = opaque
	sc.gray = gray
	sc.gray1, sc.gray2, sc.gray4 = gray1, gray2, gray4
	sc.palCount = palCount
	sc.lastRaw, sc.lastPair, sc.lastIdx, sc.hasLast = lastRaw, lastPair, lastIdx, hasLast
	return rowsBuf, false
}

// finishWithRemap 根据全页增量探测结果生成最优无损格式、调色板及1B探测索引到目标索引或灰阶的256项映射表
// 入参: totalPixels 图像总像素数
// 返回: pngScanResult 无损编码格式与调色板, [256]byte 原始探测索引到最终值映射表
func (sc *pngStreamScanner) finishWithRemap(totalPixels int64) (pngScanResult, [256]byte) {
	var remap [256]byte
	opaque := sc.opaque || sc.knownOpaque
	if sc.gray && opaque {
		for i := range sc.palCount {
			remap[i] = byte(sc.colors[i].color)
		}
		if sc.gray1 {
			return pngScanResult{colorType: 0, bitDepth: 1, bpp: 1}, remap
		}
		if sc.gray2 {
			return pngScanResult{colorType: 0, bitDepth: 2, bpp: 1}, remap
		}
		if sc.gray4 {
			return pngScanResult{colorType: 0, bitDepth: 4, bpp: 1}, remap
		}
		if sc.tooMany || sc.palCount > 16 || int64(sc.palCount)*3+24 >= totalPixels/2 {
			return pngScanResult{colorType: 0, bitDepth: 8, bpp: 1}, remap
		}
	}
	fallbackBPP := int64(4)
	if sc.gray && opaque {
		fallbackBPP = 2
	} else if opaque {
		fallbackBPP = 3
	}
	if !sc.tooMany && sc.palCount > 0 && int64(sc.palCount)*3+16 < totalPixels*(fallbackBPP-1) {
		type sortItem struct {
			entry   pngPalEntry
			origIdx int
		}
		var items [256]sortItem
		sorted := items[:sc.palCount]
		for i := range sc.palCount {
			sorted[i] = sortItem{entry: sc.colors[i], origIdx: i}
		}
		slices.SortFunc(sorted, func(a, b sortItem) int {
			aa, ba := a.entry.color>>24, b.entry.color>>24
			if aa < 255 && ba == 255 {
				return -1
			}
			if aa == 255 && ba < 255 {
				return 1
			}
			if c := cmp.Compare(b.entry.freq, a.entry.freq); c != 0 {
				return c
			}
			return cmp.Compare(a.entry.color, b.entry.color)
		})
		bitDepth := byte(8)
		switch {
		case sc.palCount <= 2:
			bitDepth = 1
		case sc.palCount <= 4:
			bitDepth = 2
		case sc.palCount <= 16:
			bitDepth = 4
		}
		res := pngScanResult{
			colorType: 3,
			bitDepth:  bitDepth,
			bpp:       1,
			palCount:  sc.palCount,
		}
		for idx, it := range sorted {
			c := it.entry.color
			r, g, b, a := byte(c), byte(c>>8), byte(c>>16), byte(c>>24)
			res.palRGB[idx*3] = r
			res.palRGB[idx*3+1] = g
			res.palRGB[idx*3+2] = b
			res.palAlpha[idx] = a
			if a < 255 {
				res.trnsCount = idx + 1
			}
			remap[it.origIdx] = byte(idx)
			slot := ((c * 0x9e3779b1) >> 23) & pngPalHashMask
			for res.hashVals[slot] != 0 {
				slot = (slot + 1) & pngPalHashMask
			}
			res.hashKeys[slot] = c
			res.hashVals[slot] = uint16(idx + 1)
		}
		return res, remap
	}
	if sc.gray && !opaque {
		return pngScanResult{colorType: 4, bitDepth: 8, bpp: 2}, remap
	}
	if opaque {
		return pngScanResult{colorType: 2, bitDepth: 8, bpp: 3}, remap
	}
	return pngScanResult{colorType: 6, bitDepth: 8, bpp: 4}, remap
}

// finish 根据全页增量探测结果生成最优无损RFC 2083颜色类型、位深与调色板查找表
// 入参: totalPixels 图像总像素数
// 返回: pngScanResult 无损编码格式与调色板查找表
func (sc *pngStreamScanner) finish(totalPixels int64) pngScanResult {
	opaque := sc.opaque || sc.knownOpaque
	if sc.gray && opaque {
		if sc.gray1 {
			return pngScanResult{colorType: 0, bitDepth: 1, bpp: 1}
		}
		if sc.gray2 {
			return pngScanResult{colorType: 0, bitDepth: 2, bpp: 1}
		}
		if sc.gray4 {
			return pngScanResult{colorType: 0, bitDepth: 4, bpp: 1}
		}
		if sc.tooMany || sc.palCount > 16 || int64(sc.palCount)*3+24 >= totalPixels/2 {
			return pngScanResult{colorType: 0, bitDepth: 8, bpp: 1}
		}
	}
	fallbackBPP := int64(4)
	if sc.gray && opaque {
		fallbackBPP = 2
	} else if opaque {
		fallbackBPP = 3
	}
	if !sc.tooMany && sc.palCount > 0 && int64(sc.palCount)*3+16 < totalPixels*(fallbackBPP-1) {
		sorted := sc.colors[:sc.palCount]
		slices.SortFunc(sorted, func(a, b pngPalEntry) int {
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
		case sc.palCount <= 2:
			bitDepth = 1
		case sc.palCount <= 4:
			bitDepth = 2
		case sc.palCount <= 16:
			bitDepth = 4
		}
		res := pngScanResult{
			colorType: 3,
			bitDepth:  bitDepth,
			bpp:       1,
			palCount:  sc.palCount,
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
	if sc.gray && !opaque {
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
		v := s.hashVals[slot]
		if v == 0 {
			return 0
		}
		if s.hashKeys[slot] == key {
			return byte(v - 1)
		}
		slot = (slot + 1) & pngPalHashMask
	}
}

// lookupPaletteCold 在首槽未命中或半透明预乘像素时执行反预乘与安全开放寻址查表
// 入参: raw 打包RGBA像素值, premul 是否为预乘像素
// 返回: byte 调色板索引
//
//go:noinline
func (s *pngScanResult) lookupPaletteCold(raw uint32, premul bool) byte {
	key := raw
	if premul && raw < 0xFF000000 {
		key = pngUnpremulKey(byte(raw), byte(raw>>8), byte(raw>>16), byte(raw>>24), true)
	}
	return s.lookupPaletteIndex(key)
}

// flush 将位流拼接缓冲内累积字节写出到底层io.Writer
// 返回: error 写入错误
func (s *pngBitStitcher) flush() error {
	if s.n == 0 {
		return nil
	}
	_, err := s.dst.Write(s.buf[:s.n])
	s.n = 0
	return err
}

// alignForStored 仅在后续条带包含Stored块且当前非字节对齐时写入标准空Stored同步块以归零位偏移
// 返回: error 写入错误
func (s *pngBitStitcher) alignForStored() error {
	if s.nb == 0 {
		return nil
	}
	if s.n+8 > len(s.buf) {
		if err := s.flush(); err != nil {
			return err
		}
	}
	s.nb += 3
	if s.nb >= 8 {
		s.buf[s.n] = byte(s.acc)
		s.n++
		s.acc >>= 8
		s.nb -= 8
	}
	if s.nb > 0 {
		s.buf[s.n] = byte(s.acc)
		s.n++
		s.acc = 0
		s.nb = 0
	}
	s.buf[s.n] = 0x00
	s.buf[s.n+1] = 0x00
	s.buf[s.n+2] = 0xFF
	s.buf[s.n+3] = 0xFF
	s.n += 4
	return nil
}

// append 按64-bit移位快路径将单个条带的完整字节与尾部残留比特无Z_SYNC_FLUSH拼接写入位流
// 入参: data 条带已编码整字节切片, tailByte 尾部低位残留比特, tailBits 尾部有效比特数(0..7), usedStored 该条带是否含Stored块
// 返回: error 写入错误
func (s *pngBitStitcher) append(data []byte, tailByte byte, tailBits uint, usedStored bool) error {
	if usedStored && s.nb > 0 {
		if err := s.alignForStored(); err != nil {
			return err
		}
	}
	if s.nb == 0 {
		if len(data) > 0 {
			if s.n > 0 {
				if err := s.flush(); err != nil {
					return err
				}
			}
			if _, err := s.dst.Write(data); err != nil {
				return err
			}
		}
		if tailBits > 0 {
			s.acc = uint64(tailByte) & ((uint64(1) << tailBits) - 1)
			s.nb = tailBits
		}
		return nil
	}
	shift := s.nb
	rshift := 64 - shift
	i := 0
	lim := len(data)
	for i+8 <= lim {
		if s.n+16 > len(s.buf) {
			if err := s.flush(); err != nil {
				return err
			}
		}
		v := binary.LittleEndian.Uint64(data[i:])
		binary.LittleEndian.PutUint64(s.buf[s.n:], s.acc|(v<<shift))
		s.n += 8
		s.acc = v >> rshift
		i += 8
	}
	if s.n+16 > len(s.buf) {
		if err := s.flush(); err != nil {
			return err
		}
	}
	for ; i < lim; i++ {
		s.acc |= uint64(data[i]) << shift
		s.buf[s.n] = byte(s.acc)
		s.n++
		s.acc >>= 8
	}
	if tailBits > 0 {
		s.acc |= (uint64(tailByte) & ((uint64(1) << tailBits) - 1)) << s.nb
		s.nb += tailBits
		if s.nb >= 8 {
			s.buf[s.n] = byte(s.acc)
			s.n++
			s.acc >>= 8
			s.nb -= 8
		}
	}
	return nil
}

// finish 补零写出最后残留比特并刷出全部缓冲字节至底层io.Writer
// 返回: error 写入错误
func (s *pngBitStitcher) finish() error {
	if s.nb > 0 {
		if s.n+1 > len(s.buf) {
			if err := s.flush(); err != nil {
				return err
			}
		}
		s.buf[s.n] = byte(s.acc)
		s.n++
		s.acc = 0
		s.nb = 0
	}
	return s.flush()
}
