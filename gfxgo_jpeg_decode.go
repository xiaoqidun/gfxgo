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
	"image/jpeg"
	"runtime"
	"sync"
	"sync/atomic"
)

// JPEG标记、10位Huffman快查表与ITU-T T.81 IEEE 1180定点IDCT常量
const (
	jpegMarkerSOI   = 0xD8
	jpegMarkerEOI   = 0xD9
	jpegMarkerSOF0  = 0xC0
	jpegMarkerDHT   = 0xC4
	jpegMarkerDQT   = 0xDB
	jpegMarkerDRI   = 0xDD
	jpegMarkerSOS   = 0xDA
	jpegMarkerRST0  = 0xD0
	jpegMarkerRST7  = 0xD7
	jpegMarkerAPP0  = 0xE0
	jpegMarkerAPP14 = 0xEE
	jpegMarkerCOM   = 0xFE
	jpegMarkerTEM   = 0x01
	jpegDecLutBits  = 10
	jpegDecLutSize  = 1 << jpegDecLutBits
	idctFix0298     = 9786
	idctFix0390     = 12785
	idctFix0541     = 17734
	idctFix0765     = 25080
	idctFix0899     = 29490
	idctFix1175     = 38531
	idctFix1501     = 49195
	idctFix1847     = 60547
	idctFix1961     = 64277
	idctFix2053     = 67277
	idctFix2562     = 83982
	idctFix3072     = 100687
)

// jpegDecWorkPool与jpegDecFramePool复用MCU解块缓冲与帧级解码表以消除解码临时堆分配
var (
	jpegDecFramePool = sync.Pool{
		New: func() any {
			return &jpegDecFrame{}
		},
	}
	jpegDecWorkPool = sync.Pool{
		New: func() any {
			return &jpegDecMCUWork{}
		},
	}
)

// JPEGDecodeOptions 定义纯Go高性能JPEG解码选项，Workers非正时在含DRI复位标记的图像上自动多核并行解码
type JPEGDecodeOptions struct {
	Workers int
}

// jpegDecHuff 保存10位快速查表与11..16位规范慢查表以实现单次查表命中99.5%+符号
type jpegDecHuff struct {
	valid     bool
	lut       [jpegDecLutSize]uint16
	maxCode   [16]int32
	valOffset [16]int32
	vals      [256]uint8
}

// jpegDecComp 描述SOF0与SOS解析后的单分量采样因子与表索引
type jpegDecComp struct {
	id    byte
	h, v  int
	qtIdx int
	dcTab int
	acTab int
}

// jpegDecFrame 复用解析帧头所需的量化表、Huffman解码表与分量元数据
type jpegDecFrame struct {
	width          int
	height         int
	nComp          int
	comps          [3]jpegDecComp
	qtValid        [4]bool
	qt             [4][64]int32
	dcHuff         [4]jpegDecHuff
	acHuff         [4]jpegDecHuff
	ri             int
	hasJFIF        bool
	hasAdobe       bool
	adobeTransform byte
	scanStart      int
}

// jpegDecMCUWork 复用单个Worker解码MCU所需的系数、IDCT中间态与8x8像素块缓冲
type jpegDecMCUWork struct {
	coeff [64]int32
	ws    [64]int64
	yBlk  [4][64]uint8
	cbBlk [64]uint8
	crBlk [64]uint8
}

// jpegBitReader 实现面向内存切片的64位MSB-first无分支位流与SWAR 0xFF批读取器
type jpegBitReader struct {
	data   []byte
	pos    int
	end    int
	bits   uint64
	nBits  uint
	marker byte
	err    bool
}

// jpegRSTSpan 保存单个DRI复位区间在熵流中的起止偏移
type jpegRSTSpan struct {
	start int
	end   int
}

// DecodeJPEG 高速解码JPEG字节流为*image.RGBA、*image.Gray或标准库image.Image
// 入参: data JPEG原始字节切片, opts 解码选项
// 返回: image.Image 解码结果图像, error 解码错误
func DecodeJPEG(data []byte, opts JPEGDecodeOptions) (image.Image, error) {
	return DecodeJPEGContext(context.Background(), data, opts)
}

// DecodeJPEGContext 高速解码JPEG字节流并响应Context取消，常见8-bit Baseline DCT直出*image.RGBA或*image.Gray，其余平滑回退标准库
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项
// 返回: image.Image 解码结果图像, error 解码或取消错误
func DecodeJPEGContext(ctx context.Context, data []byte, opts JPEGDecodeOptions) (image.Image, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(data) < 4 {
		return nil, ErrInvalid
	}
	frame := acquireJPEGDecFrame()
	ok := parseJPEGBaselineHeader(data, frame)
	if ok {
		var img image.Image
		var decOK bool
		var cerr error
		if frame.nComp == 1 {
			gray := image.NewGray(image.Rect(0, 0, frame.width, frame.height))
			decOK, cerr = decodeJPEGBaselinePixels(ctx, data, frame, gray.Pix, gray.Stride, true, opts.Workers)
			if cerr != nil {
				releaseJPEGDecFrame(frame)
				return nil, cerr
			}
			if decOK {
				img = gray
			}
		} else {
			rgba := image.NewRGBA(image.Rect(0, 0, frame.width, frame.height))
			decOK, cerr = decodeJPEGBaselinePixels(ctx, data, frame, rgba.Pix, rgba.Stride, false, opts.Workers)
			if cerr != nil {
				releaseJPEGDecFrame(frame)
				return nil, cerr
			}
			if decOK {
				img = rgba
			}
		}
		releaseJPEGDecFrame(frame)
		if decOK {
			return img, nil
		}
	} else {
		releaseJPEGDecFrame(frame)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return jpeg.Decode(bytes.NewReader(data))
}

// DecodeJPEGToSurface 高速解码JPEG字节流并直接输出不透明PixelRGBA8Premul像素表面
// 入参: data JPEG原始字节切片, opts 解码选项
// 返回: *Surface 像素表面, error 解码错误
func DecodeJPEGToSurface(data []byte, opts JPEGDecodeOptions) (*Surface, error) {
	return DecodeJPEGToSurfaceContext(context.Background(), data, opts)
}

// DecodeJPEGToSurfaceContext 高速解码JPEG字节流并直接输出不透明PixelRGBA8Premul表面，消除中间YCbCr整图分配并响应Context取消
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项
// 返回: *Surface 像素表面, error 解码或取消错误
func DecodeJPEGToSurfaceContext(ctx context.Context, data []byte, opts JPEGDecodeOptions) (*Surface, error) {
	return decodeJPEGToSurfaceInternal(ctx, data, opts, false)
}

// DecodeJPEGToSurfacePooled 高速解码JPEG字节流并直接输出可归还池化的不透明PixelRGBA8Premul表面
// 入参: data JPEG原始字节切片, opts 解码选项
// 返回: *Surface 池化像素表面, error 解码错误
func DecodeJPEGToSurfacePooled(data []byte, opts JPEGDecodeOptions) (*Surface, error) {
	return DecodeJPEGToSurfacePooledContext(context.Background(), data, opts)
}

// DecodeJPEGToSurfacePooledContext 高速解码JPEG字节流并直接输出可归还池化的不透明PixelRGBA8Premul表面，使用完毕可调用Release归还
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项
// 返回: *Surface 池化像素表面, error 解码或取消错误
func DecodeJPEGToSurfacePooledContext(ctx context.Context, data []byte, opts JPEGDecodeOptions) (*Surface, error) {
	return decodeJPEGToSurfaceInternal(ctx, data, opts, true)
}

// decodeJPEGToSurfaceInternal 执行JPEG直解至普通或池化不透明表面的公共实现（单分量灰度直出PixelGray8，其余直出PixelRGBA8Premul）
// 入参: ctx 取消Context, data JPEG原始字节切片, opts 解码选项, pooled 是否使用分档缓冲池分配
// 返回: *Surface 像素表面, error 解码或取消错误
func decodeJPEGToSurfaceInternal(ctx context.Context, data []byte, opts JPEGDecodeOptions, pooled bool) (*Surface, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(data) < 4 {
		return nil, ErrInvalid
	}
	frame := acquireJPEGDecFrame()
	if parseJPEGBaselineHeader(data, frame) {
		outGray := frame.nComp == 1
		fmt := PixelRGBA8Premul
		if outGray {
			fmt = PixelGray8
		}
		var surf *Surface
		var err error
		if pooled {
			surf, err = acquireSurfaceRaw(frame.width, frame.height, fmt, SRGB())
		} else {
			surf, err = NewSurface(frame.width, frame.height, fmt, SRGB())
		}
		if err != nil {
			releaseJPEGDecFrame(frame)
			return nil, err
		}
		surf.Opaque = true
		decOK, cerr := decodeJPEGBaselinePixels(ctx, data, frame, surf.Data, surf.Stride, outGray, opts.Workers)
		releaseJPEGDecFrame(frame)
		if cerr != nil {
			surf.Release()
			return nil, cerr
		}
		if decOK {
			return surf, nil
		}
		surf.Release()
	} else {
		releaseJPEGDecFrame(frame)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	img, err := jpeg.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	var surf *Surface
	if pooled {
		surf, err = SurfaceFromImagePooledContext(ctx, img, SRGB())
	} else {
		surf, err = SurfaceFromImageContext(ctx, img, SRGB())
	}
	if err != nil {
		return nil, err
	}
	surf.Opaque = true
	return surf, nil
}

// acquireJPEGDecFrame 从对象池借用并清零帧级解码元数据与表结构
// 返回: *jpegDecFrame 帧解码状态
func acquireJPEGDecFrame() *jpegDecFrame {
	f := jpegDecFramePool.Get().(*jpegDecFrame)
	f.width = 0
	f.height = 0
	f.nComp = 0
	f.ri = 0
	f.hasJFIF = false
	f.hasAdobe = false
	f.adobeTransform = 0
	f.scanStart = 0
	f.qtValid = [4]bool{}
	for i := range 4 {
		f.dcHuff[i].valid = false
		f.acHuff[i].valid = false
	}
	return f
}

// releaseJPEGDecFrame 归还帧级解码结构至对象池
// 入参: f 帧解码状态
func releaseJPEGDecFrame(f *jpegDecFrame) {
	if f != nil {
		jpegDecFramePool.Put(f)
	}
}

// parseJPEGBaselineHeader 解析JPEG段头并判断是否满足8-bit Baseline DCT Gray/YCbCr快路径条件
// 入参: data JPEG原始字节切片, f 输出帧头结构
// 返回: bool 是否可使用快速Baseline解码路径
func parseJPEGBaselineHeader(data []byte, f *jpegDecFrame) bool {
	n := len(data)
	if n < 4 || data[0] != 0xFF || data[1] != jpegMarkerSOI {
		return false
	}
	pos := 2
	hasSOF0 := false
	for pos < n {
		if data[pos] != 0xFF {
			return false
		}
		for pos < n && data[pos] == 0xFF {
			pos++
		}
		if pos >= n {
			return false
		}
		marker := data[pos]
		pos++
		if marker == 0x00 || marker == jpegMarkerTEM {
			continue
		}
		if marker == jpegMarkerEOI {
			return false
		}
		if marker >= jpegMarkerRST0 && marker <= jpegMarkerRST7 {
			continue
		}
		if pos+2 > n {
			return false
		}
		segLen := int(binary.BigEndian.Uint16(data[pos:]))
		if segLen < 2 || pos+segLen > n {
			return false
		}
		seg := data[pos+2 : pos+segLen]
		pos += segLen
		switch marker {
		case jpegMarkerDQT:
			if !parseJPEGDQT(seg, f) {
				return false
			}
		case jpegMarkerDHT:
			if !parseJPEGDHT(seg, f) {
				return false
			}
		case jpegMarkerDRI:
			if len(seg) != 2 {
				return false
			}
			f.ri = int(binary.BigEndian.Uint16(seg))
		case jpegMarkerAPP0:
			if len(seg) >= 5 && seg[0] == 'J' && seg[1] == 'F' && seg[2] == 'I' && seg[3] == 'F' && seg[4] == 0 {
				f.hasJFIF = true
			}
		case jpegMarkerAPP14:
			if len(seg) >= 12 && seg[0] == 'A' && seg[1] == 'd' && seg[2] == 'o' && seg[3] == 'b' && seg[4] == 'e' {
				f.hasAdobe = true
				f.adobeTransform = seg[11]
			}
		case jpegMarkerSOF0:
			if hasSOF0 || len(seg) < 6 {
				return false
			}
			if seg[0] != 8 {
				return false
			}
			h := int(binary.BigEndian.Uint16(seg[1:3]))
			w := int(binary.BigEndian.Uint16(seg[3:5]))
			nc := int(seg[5])
			if w <= 0 || h <= 0 || (nc != 1 && nc != 3) || len(seg) != 6+nc*3 {
				return false
			}
			f.width = w
			f.height = h
			f.nComp = nc
			for i := range nc {
				o := 6 + i*3
				hv := seg[o+1]
				ch, cv := int(hv>>4), int(hv&0x0F)
				tq := int(seg[o+2])
				if ch <= 0 || cv <= 0 || tq >= 4 {
					return false
				}
				f.comps[i] = jpegDecComp{id: seg[o], h: ch, v: cv, qtIdx: tq}
			}
			if nc == 1 {
				f.comps[0].h, f.comps[0].v = 1, 1
			} else {
				h0, v0 := f.comps[0].h, f.comps[0].v
				if f.comps[1].h != 1 || f.comps[1].v != 1 || f.comps[2].h != 1 || f.comps[2].v != 1 {
					return false
				}
				if !((h0 == 1 && v0 == 1) || (h0 == 2 && v0 == 1) || (h0 == 1 && v0 == 2) || (h0 == 2 && v0 == 2)) {
					return false
				}
			}
			hasSOF0 = true
		case jpegMarkerSOS:
			if !hasSOF0 || len(seg) < 4 {
				return false
			}
			if f.nComp == 3 {
				if f.hasAdobe {
					if f.adobeTransform != 1 {
						return false
					}
				} else if !f.hasJFIF && f.comps[0].id == 'R' && f.comps[1].id == 'G' && f.comps[2].id == 'B' {
					return false
				}
			}
			ns := int(seg[0])
			if ns != f.nComp || len(seg) != 4+ns*2 {
				return false
			}
			if seg[1+ns*2] != 0 || seg[2+ns*2] != 63 || seg[3+ns*2] != 0 {
				return false
			}
			for i := range ns {
				cs := seg[1+i*2]
				if cs != f.comps[i].id {
					return false
				}
				tdta := seg[2+i*2]
				td, ta := int(tdta>>4), int(tdta&0x0F)
				if td >= 4 || ta >= 4 || !f.qtValid[f.comps[i].qtIdx] || !f.dcHuff[td].valid || !f.acHuff[ta].valid {
					return false
				}
				f.comps[i].dcTab = td
				f.comps[i].acTab = ta
			}
			f.scanStart = pos
			return true
		case jpegMarkerCOM:
			continue
		default:
			if marker >= jpegMarkerAPP0 && marker <= 0xEF {
				continue
			}
			return false
		}
	}
	return false
}

// parseJPEGDQT 解析单个或多个8位量化表并按ZigZag顺序存入帧结构
// 入参: seg DQT段载荷, f 目标帧结构
// 返回: bool 是否为合法8位量化表段
func parseJPEGDQT(seg []byte, f *jpegDecFrame) bool {
	i := 0
	for i < len(seg) {
		pqTq := seg[i]
		i++
		pq := pqTq >> 4
		tq := int(pqTq & 0x0F)
		if pq != 0 || tq >= 4 || i+64 > len(seg) {
			return false
		}
		qt := &f.qt[tq]
		for k := range 64 {
			qt[k] = int32(seg[i+k])
		}
		f.qtValid[tq] = true
		i += 64
	}
	return i == len(seg)
}

// parseJPEGDHT 解析单个或多个Huffman码表并构建10位快速查找表与11..16位规范查找表
// 入参: seg DHT段载荷, f 目标帧结构
// 返回: bool 是否为合法Huffman段
func parseJPEGDHT(seg []byte, f *jpegDecFrame) bool {
	i := 0
	for i < len(seg) {
		if i+17 > len(seg) {
			return false
		}
		tcTh := seg[i]
		tc := tcTh >> 4
		th := int(tcTh & 0x0F)
		if tc > 1 || th >= 4 {
			return false
		}
		counts := seg[i+1 : i+17]
		i += 17
		total := 0
		for _, c := range counts {
			total += int(c)
		}
		if total > 256 || i+total > len(seg) {
			return false
		}
		vals := seg[i : i+total]
		i += total
		var h *jpegDecHuff
		if tc == 0 {
			h = &f.dcHuff[th]
		} else {
			h = &f.acHuff[th]
		}
		if !buildJPEGDecHuff(h, counts, vals) {
			return false
		}
	}
	return i == len(seg)
}

// buildJPEGDecHuff 根据DHT码长分布与符号表构建10位快速LUT和16位规范解码索引
// 入参: h 目标解码表, counts 各码长符号数(16字节), vals 符号序列
// 返回: bool 码树是否合法无溢出
func buildJPEGDecHuff(h *jpegDecHuff, counts, vals []byte) bool {
	clear(h.lut[:])
	copy(h.vals[:], vals)
	code := uint32(0)
	vi := 0
	for length := 1; length <= 16; length++ {
		cnt := int(counts[length-1])
		if cnt == 0 {
			h.maxCode[length-1] = -1
			h.valOffset[length-1] = 0
		} else {
			if code+uint32(cnt) > (uint32(1) << uint(length)) {
				return false
			}
			h.valOffset[length-1] = int32(vi) - int32(code)
			h.maxCode[length-1] = int32(code) + int32(cnt) - 1
			if length <= jpegDecLutBits {
				shift := uint(jpegDecLutBits - length)
				fill := 1 << shift
				lenPack := uint16(length) << 8
				for range cnt {
					entry := lenPack | uint16(vals[vi])
					base := int(code) << shift
					for k := range fill {
						h.lut[base+k] = entry
					}
					code++
					vi++
				}
			} else {
				code += uint32(cnt)
				vi += cnt
			}
		}
		code <<= 1
	}
	h.valid = true
	return true
}

// refill 快速将比特流重填至至少32位，连续4字节无0xFF时走SWAR单次32位加载快路
func (br *jpegBitReader) refill() {
	if br.marker == 0 && br.nBits <= 32 && br.pos+4 <= br.end {
		w := binary.BigEndian.Uint32(br.data[br.pos:])
		if ((^w - 0x01010101) & w & 0x80808080) == 0 {
			br.bits |= uint64(w) << (32 - br.nBits)
			br.nBits += 32
			br.pos += 4
			return
		}
	}
	for br.nBits <= 56 {
		if br.marker != 0 || br.pos >= br.end {
			break
		}
		b := br.data[br.pos]
		br.pos++
		if b == 0xFF {
			for br.pos < br.end && br.data[br.pos] == 0xFF {
				br.pos++
			}
			if br.pos >= br.end {
				br.marker = jpegMarkerEOI
				break
			}
			next := br.data[br.pos]
			br.pos++
			if next != 0x00 {
				br.marker = next
				break
			}
		}
		br.bits |= uint64(b) << (56 - br.nBits)
		br.nBits += 8
	}
}

// decodeHuff 通过10位快速查表或11..16位规范表解码单个Huffman符号
// 入参: h 解码表指针
// 返回: byte 解码符号
func (br *jpegBitReader) decodeHuff(h *jpegDecHuff) byte {
	if br.nBits < 16 {
		br.refill()
	}
	if br.nBits == 0 {
		br.err = true
		return 0
	}
	if entry := h.lut[br.bits>>(64-jpegDecLutBits)]; entry != 0 {
		n := uint(entry >> 8)
		if n <= br.nBits {
			br.bits <<= n
			br.nBits -= n
			return byte(entry)
		}
		br.err = true
		return 0
	}
	if br.nBits < 16 {
		br.refill()
	}
	for length := jpegDecLutBits + 1; length <= 16; length++ {
		if uint(length) > br.nBits {
			br.err = true
			return 0
		}
		code := int32(br.bits >> uint(64-length))
		if code <= h.maxCode[length-1] {
			br.bits <<= uint(length)
			br.nBits -= uint(length)
			return h.vals[code+h.valOffset[length-1]]
		}
	}
	br.err = true
	return 0
}

// syncRestart 在DRI复位间隔边界校验并消费预期RST0..RST7标记后清空位缓冲
// 入参: expected 预期复位标记(0xD0..0xD7)
// 返回: bool 复位标记是否匹配
func (br *jpegBitReader) syncRestart(expected byte) bool {
	if br.marker == 0 {
		if br.nBits >= 8 {
			return false
		}
		for br.pos < br.end && br.data[br.pos] != 0xFF {
			br.pos++
		}
		for br.pos < br.end && br.data[br.pos] == 0xFF {
			br.pos++
		}
		if br.pos >= br.end {
			return false
		}
		br.marker = br.data[br.pos]
		br.pos++
	}
	if br.marker != expected {
		return false
	}
	br.bits = 0
	br.nBits = 0
	br.marker = 0
	return true
}

// decodeJPEGBlock 使用局部寄存器位流与10位LUT内联快路解码单个8x8块并反量化，返回最新DC、非零行位图、是否纯DC块及纯DC像素值
// 入参: br 位流读取器, dcH DC解码表, acH AC解码表, qt 量化表(ZigZag序), prevDC 上一块DC值, blk 自然序反量化系数缓冲
// 返回: int32 更新后DC值, uint8 非零行位图, bool 是否仅含DC非零项, uint8 若纯DC块时的8位输出值
func decodeJPEGBlock(br *jpegBitReader, dcH, acH *jpegDecHuff, qt *[64]int32, prevDC int32, blk *[64]int32) (int32, uint8, bool, uint8) {
	data := br.data
	pos := br.pos
	end := br.end
	bits := br.bits
	nBits := br.nBits
	marker := br.marker
	if nBits < 32 {
		if marker == 0 && pos+4 <= end {
			w := binary.BigEndian.Uint32(data[pos:])
			if ((^w - 0x01010101) & w & 0x80808080) == 0 {
				bits |= uint64(w) << (32 - nBits)
				nBits += 32
				pos += 4
			} else {
				br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
				br.refill()
				pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
			}
		} else {
			br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
			br.refill()
			pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
		}
	}
	var s byte
	if entry := dcH.lut[bits>>(64-jpegDecLutBits)]; entry != 0 {
		n := uint(entry >> 8)
		if n > nBits {
			br.err = true
			return prevDC, 0, false, 0
		}
		bits <<= n
		nBits -= n
		s = byte(entry)
	} else {
		br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
		s = br.decodeHuff(dcH)
		if br.err {
			return prevDC, 0, false, 0
		}
		pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
	}
	if s > 11 {
		br.err = true
		return prevDC, 0, false, 0
	}
	dc := prevDC
	if s > 0 {
		sn := uint(s)
		if nBits < sn {
			br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
			br.refill()
			pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
			if nBits < sn {
				br.err = true
				return prevDC, 0, false, 0
			}
		}
		signMask := int32(int64(bits) >> 63)
		raw := int32(bits >> (64 - sn))
		bits <<= sn
		nBits -= sn
		dc += raw + (^signMask & ((-1 << sn) + 1))
	}
	if nBits < 32 {
		if marker == 0 && pos+4 <= end {
			w := binary.BigEndian.Uint32(data[pos:])
			if ((^w - 0x01010101) & w & 0x80808080) == 0 {
				bits |= uint64(w) << (32 - nBits)
				nBits += 32
				pos += 4
			} else {
				br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
				br.refill()
				pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
			}
		} else {
			br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
			br.refill()
			pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
		}
	}
	acLUT := &acH.lut
	var rs byte
	if entry := acLUT[bits>>(64-jpegDecLutBits)]; entry != 0 {
		n := uint(entry >> 8)
		if n > nBits {
			br.err = true
			return dc, 0, false, 0
		}
		bits <<= n
		nBits -= n
		rs = byte(entry)
	} else {
		br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
		rs = br.decodeHuff(acH)
		if br.err {
			return dc, 0, false, 0
		}
		pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
	}
	if rs == 0 {
		br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
		return dc, 0, true, jpegClampU8(((dc*qt[0] + 4) >> 3) + 128)
	}
	clear(blk[:])
	blk[0] = dc * qt[0]
	var rowNZ uint8 = 1
	k := 1
	for {
		r := int(rs >> 4)
		sz := uint(rs & 0x0F)
		if sz == 0 {
			if r != 15 {
				break
			}
			k += 16
			if k >= 64 {
				break
			}
		} else {
			k += r
			if k >= 64 {
				br.err = true
				return dc, 0, false, 0
			}
			if nBits < sz {
				br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
				br.refill()
				pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
				if nBits < sz {
					br.err = true
					return dc, 0, false, 0
				}
			}
			signMask := int32(int64(bits) >> 63)
			raw := int32(bits >> (64 - sz))
			bits <<= sz
			nBits -= sz
			v := raw + (^signMask & ((-1 << sz) + 1))
			nat := jpegNaturalOrder[k]
			blk[nat] = v * qt[k]
			rowNZ |= 1 << (nat >> 3)
			k++
			if k >= 64 {
				break
			}
		}
		if nBits < 26 {
			if marker == 0 && pos+4 <= end {
				w := binary.BigEndian.Uint32(data[pos:])
				if ((^w - 0x01010101) & w & 0x80808080) == 0 {
					bits |= uint64(w) << (32 - nBits)
					nBits += 32
					pos += 4
				} else {
					br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
					br.refill()
					pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
				}
			} else {
				br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
				br.refill()
				pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
			}
		}
		if entry := acLUT[bits>>(64-jpegDecLutBits)]; entry != 0 {
			n := uint(entry >> 8)
			if n > nBits {
				br.err = true
				return dc, 0, false, 0
			}
			bits <<= n
			nBits -= n
			rs = byte(entry)
		} else {
			br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
			rs = br.decodeHuff(acH)
			if br.err {
				return dc, 0, false, 0
			}
			pos, bits, nBits, marker = br.pos, br.bits, br.nBits, br.marker
		}
		if rs == 0 {
			break
		}
	}
	br.pos, br.bits, br.nBits, br.marker = pos, bits, nBits, marker
	return dc, rowNZ, false, 0
}

// jpegClampU8 将IDCT输出整数无分支裁剪至[0,255]字节
// 入参: v 整数像素值
// 返回: uint8 裁剪后字节
func jpegClampU8(v int32) uint8 {
	if uint32(v)&^uint32(0xFF) == 0 {
		return uint8(v)
	}
	if v < 0 {
		return 0
	}
	return 255
}

// jpegIDCTLLM 执行严格符合ITU-T T.81 IEEE 1180精度的8x8二维IDCT，优先调度AVX2/NEON 32-bit定点内核并在单行或超幅值时回退无截断int64实现
// 入参: src 自然序反量化8x8系数, ws 复用64项int64工作区, rowNZ 非零行位图, dst 输出8x8字节块
func jpegIDCTLLM(src *[64]int32, ws *[64]int64, rowNZ uint8, dst *[64]uint8) {
	if rowNZ > 1 && simdJPEGIDCTLLM(src, dst) {
		return
	}
	jpegIDCTLLMScalar(src, ws, rowNZ, dst)
}

// jpegIDCTLLMScalar 执行无截断15位定点int64标量8x8二维IDCT，按非零行位图跳过空行并复用工作区
// 入参: src 自然序反量化8x8系数, ws 复用64项int64工作区, rowNZ 非零行位图, dst 输出8x8字节块
func jpegIDCTLLMScalar(src *[64]int32, ws *[64]int64, rowNZ uint8, dst *[64]uint8) {
	for y := range 8 {
		w := ws[y*8 : y*8+8]
		if (rowNZ & (1 << y)) == 0 {
			w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7] = 0, 0, 0, 0, 0, 0, 0, 0
			continue
		}
		r := src[y*8 : y*8+8]
		s0 := int64(r[0])
		s1 := int64(r[1])
		s2 := int64(r[2])
		s3 := int64(r[3])
		s4 := int64(r[4])
		s5 := int64(r[5])
		s6 := int64(r[6])
		s7 := int64(r[7])
		if s1|s2|s3|s4|s5|s6|s7 == 0 {
			dc := s0 << 15
			w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7] = dc, dc, dc, dc, dc, dc, dc, dc
			continue
		}
		z1 := (s2 + s6) * idctFix0541
		tmp2 := z1 - s6*idctFix1847
		tmp3 := z1 + s2*idctFix0765
		tmp0 := (s0 + s4) << 15
		tmp1 := (s0 - s4) << 15
		tmp10 := tmp0 + tmp3
		tmp13 := tmp0 - tmp3
		tmp11 := tmp1 + tmp2
		tmp12 := tmp1 - tmp2
		tmp0 = s7
		tmp1 = s5
		tmp2 = s3
		tmp3 = s1
		z1 = tmp0 + tmp3
		z2 := tmp1 + tmp2
		z3 := tmp0 + tmp2
		z4 := tmp1 + tmp3
		z5 := (z3 + z4) * idctFix1175
		tmp0 *= idctFix0298
		tmp1 *= idctFix2053
		tmp2 *= idctFix3072
		tmp3 *= idctFix1501
		z1 *= -idctFix0899
		z2 *= -idctFix2562
		z3 *= -idctFix1961
		z4 *= -idctFix0390
		z3 += z5
		z4 += z5
		tmp0 += z1 + z3
		tmp1 += z2 + z4
		tmp2 += z2 + z3
		tmp3 += z1 + z4
		w[0] = tmp10 + tmp3
		w[7] = tmp10 - tmp3
		w[1] = tmp11 + tmp2
		w[6] = tmp11 - tmp2
		w[2] = tmp12 + tmp1
		w[5] = tmp12 - tmp1
		w[3] = tmp13 + tmp0
		w[4] = tmp13 - tmp0
	}
	if rowNZ == 1 {
		for x := range 8 {
			v := jpegClampU8(int32(((ws[x] + (1 << 17)) >> 18) + 128))
			dst[x] = v
			dst[8+x] = v
			dst[16+x] = v
			dst[24+x] = v
			dst[32+x] = v
			dst[40+x] = v
			dst[48+x] = v
			dst[56+x] = v
		}
		return
	}
	for x := range 8 {
		w0 := ws[x]
		w1 := ws[8+x]
		w2 := ws[16+x]
		w3 := ws[24+x]
		w4 := ws[32+x]
		w5 := ws[40+x]
		w6 := ws[48+x]
		w7 := ws[56+x]
		if w1|w2|w3|w4|w5|w6|w7 == 0 {
			v := jpegClampU8(int32(((w0 + (1 << 17)) >> 18) + 128))
			dst[x] = v
			dst[8+x] = v
			dst[16+x] = v
			dst[24+x] = v
			dst[32+x] = v
			dst[40+x] = v
			dst[48+x] = v
			dst[56+x] = v
			continue
		}
		z1 := (w2 + w6) * idctFix0541
		tmp2 := z1 - w6*idctFix1847
		tmp3 := z1 + w2*idctFix0765
		tmp0 := (w0 + w4) << 15
		tmp1 := (w0 - w4) << 15
		tmp10 := tmp0 + tmp3 + (1 << 32)
		tmp13 := tmp0 - tmp3 + (1 << 32)
		tmp11 := tmp1 + tmp2 + (1 << 32)
		tmp12 := tmp1 - tmp2 + (1 << 32)
		tmp0 = w7
		tmp1 = w5
		tmp2 = w3
		tmp3 = w1
		z1 = tmp0 + tmp3
		z2 := tmp1 + tmp2
		z3 := tmp0 + tmp2
		z4 := tmp1 + tmp3
		z5 := (z3 + z4) * idctFix1175
		tmp0 *= idctFix0298
		tmp1 *= idctFix2053
		tmp2 *= idctFix3072
		tmp3 *= idctFix1501
		z1 *= -idctFix0899
		z2 *= -idctFix2562
		z3 *= -idctFix1961
		z4 *= -idctFix0390
		z3 += z5
		z4 += z5
		tmp0 += z1 + z3
		tmp1 += z2 + z4
		tmp2 += z2 + z3
		tmp3 += z1 + z4
		dst[x] = jpegClampU8(int32(((tmp10 + tmp3) >> 33) + 128))
		dst[56+x] = jpegClampU8(int32(((tmp10 - tmp3) >> 33) + 128))
		dst[8+x] = jpegClampU8(int32(((tmp11 + tmp2) >> 33) + 128))
		dst[48+x] = jpegClampU8(int32(((tmp11 - tmp2) >> 33) + 128))
		dst[16+x] = jpegClampU8(int32(((tmp12 + tmp1) >> 33) + 128))
		dst[40+x] = jpegClampU8(int32(((tmp12 - tmp1) >> 33) + 128))
		dst[24+x] = jpegClampU8(int32(((tmp13 + tmp0) >> 33) + 128))
		dst[32+x] = jpegClampU8(int32(((tmp13 - tmp0) >> 33) + 128))
	}
}

// fillBlockU8 将8x8字节块全部填充为单值
// 入参: blk 字节块指针, v 填充字节
func fillBlockU8(blk *[64]uint8, v uint8) {
	w := uint64(v) * 0x0101010101010101
	for i := 0; i < 64; i += 8 {
		binary.LittleEndian.PutUint64(blk[i:], w)
	}
}

// scanJPEGRSTSpans 扫描熵流中的DRI复位标记位置以切分可并发解码的独立区间
// 入参: data JPEG完整字节流, start 熵流起点, expectedCount 预期区间数
// 返回: []jpegRSTSpan 区间切片, bool 是否精确匹配预期复位结构
func scanJPEGRSTSpans(data []byte, start, expectedCount int) ([]jpegRSTSpan, bool) {
	spans := make([]jpegRSTSpan, 0, expectedCount)
	segStart := start
	rstIdx := 0
	pos := start
	n := len(data)
	for pos < n {
		idx := bytes.IndexByte(data[pos:], 0xFF)
		if idx < 0 {
			break
		}
		markPos := pos + idx
		p := markPos + 1
		for p < n && data[p] == 0xFF {
			p++
		}
		if p >= n {
			break
		}
		b := data[p]
		p++
		if b == 0x00 {
			pos = p
			continue
		}
		if b == byte(jpegMarkerRST0+(rstIdx&7)) {
			spans = append(spans, jpegRSTSpan{start: segStart, end: markPos})
			segStart = p
			rstIdx++
			pos = p
			continue
		}
		if b == jpegMarkerEOI {
			spans = append(spans, jpegRSTSpan{start: segStart, end: markPos})
			return spans, len(spans) == expectedCount
		}
		return nil, false
	}
	if segStart < n {
		spans = append(spans, jpegRSTSpan{start: segStart, end: n})
	}
	return spans, len(spans) == expectedCount
}

// decodeJPEGBaselinePixels 解码Baseline DCT全部MCU并直出Gray8或RGBA8目标缓冲，含DRI时自动多核并行
// 入参: ctx 取消Context, data JPEG原始字节, f 帧解码配置, dst 目标像素切片, stride 目标行跨度, outGray 是否输出单字节Gray8, workers 并行Worker数
// 返回: bool 是否解码成功(false表示平滑回退标准库), error Context取消错误
func decodeJPEGBaselinePixels(ctx context.Context, data []byte, f *jpegDecFrame, dst []byte, stride int, outGray bool, workers int) (bool, error) {
	mcuW := f.comps[0].h * 8
	mcuH := f.comps[0].v * 8
	mcuCols := (f.width + mcuW - 1) / mcuW
	mcuRows := (f.height + mcuH - 1) / mcuH
	totalMCUs := mcuCols * mcuRows
	if workers <= 0 {
		workers = min(8, runtime.GOMAXPROCS(0))
	}
	if f.ri > 0 && workers > 1 && totalMCUs >= f.ri*2 && totalMCUs >= 256 {
		numIntervals := (totalMCUs + f.ri - 1) / f.ri
		if spans, ok := scanJPEGRSTSpans(data, f.scanStart, numIntervals); ok {
			return decodeJPEGRSTParallel(ctx, data, f, spans, mcuW, mcuH, mcuCols, totalMCUs, dst, stride, outGray, min(workers, numIntervals))
		}
	}
	work := jpegDecWorkPool.Get().(*jpegDecMCUWork)
	defer jpegDecWorkPool.Put(work)
	br := jpegBitReader{data: data, pos: f.scanStart, end: len(data)}
	var prevDC [3]int32
	rstCount := 0
	rstIdx := 0
	for mcuIdx := range totalMCUs {
		if mcuIdx&255 == 0 {
			if err := ctx.Err(); err != nil {
				return false, err
			}
		}
		if f.ri > 0 && rstCount == f.ri {
			if !br.syncRestart(byte(jpegMarkerRST0 + (rstIdx & 7))) {
				return false, nil
			}
			prevDC = [3]int32{}
			rstCount = 0
			rstIdx++
		}
		mx := (mcuIdx % mcuCols) * mcuW
		my := (mcuIdx / mcuCols) * mcuH
		if !decodeAndWriteMCU(&br, f, work, &prevDC, dst, stride, mx, my, outGray) {
			return false, nil
		}
		rstCount++
	}
	return true, nil
}

// decodeJPEGRSTParallel 多核并发解码带DRI复位标记的独立MCU区间并无锁直写目标像素缓冲
// 入参: ctx 取消Context, data JPEG字节流, f 帧配置, spans 独立RST区间列表, mcuW/mcuH/mcuCols/totalMCUs MCU几何参数, dst 目标缓冲, stride 行跨度, outGray 是否输出Gray8, workers 并发Worker数
// 返回: bool 是否全部区间解码成功, error Context取消错误
func decodeJPEGRSTParallel(ctx context.Context, data []byte, f *jpegDecFrame, spans []jpegRSTSpan, mcuW, mcuH, mcuCols, totalMCUs int, dst []byte, stride int, outGray bool, workers int) (bool, error) {
	var nextIdx atomic.Int32
	var failed atomic.Bool
	var ctxErrMu sync.Mutex
	var ctxErr error
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			work := jpegDecWorkPool.Get().(*jpegDecMCUWork)
			defer jpegDecWorkPool.Put(work)
			for {
				if failed.Load() {
					return
				}
				iv := int(nextIdx.Add(1) - 1)
				if iv >= len(spans) {
					return
				}
				if err := ctx.Err(); err != nil {
					ctxErrMu.Lock()
					if ctxErr == nil {
						ctxErr = err
					}
					ctxErrMu.Unlock()
					failed.Store(true)
					return
				}
				sp := spans[iv]
				br := jpegBitReader{data: data, pos: sp.start, end: sp.end}
				var prevDC [3]int32
				mStart := iv * f.ri
				mEnd := min(mStart+f.ri, totalMCUs)
				for mcuIdx := mStart; mcuIdx < mEnd; mcuIdx++ {
					mx := (mcuIdx % mcuCols) * mcuW
					my := (mcuIdx / mcuCols) * mcuH
					if !decodeAndWriteMCU(&br, f, work, &prevDC, dst, stride, mx, my, outGray) {
						failed.Store(true)
						return
					}
				}
			}
		}()
	}
	wg.Wait()
	if ctxErr != nil {
		return false, ctxErr
	}
	return !failed.Load(), nil
}

// decodeAndWriteMCU 解码单个MCU（含DC-only快通与IDCT）并按子采样格式直写Gray8或RGBA8目标区域
// 入参: br 位流读取器, f 帧配置, work 复用工作块, prevDC 分量DC预测状态, dst 目标像素缓冲, stride 行跨度, mx/my MCU左上像素坐标, outGray 是否输出单字节Gray8
// 返回: bool 是否解码无误
func decodeAndWriteMCU(br *jpegBitReader, f *jpegDecFrame, work *jpegDecMCUWork, prevDC *[3]int32, dst []byte, stride, mx, my int, outGray bool) bool {
	if f.nComp == 1 {
		c0 := &f.comps[0]
		dc, rowNZ, dcOnly, dcVal := decodeJPEGBlock(br, &f.dcHuff[c0.dcTab], &f.acHuff[c0.acTab], &f.qt[c0.qtIdx], prevDC[0], &work.coeff)
		if br.err {
			return false
		}
		prevDC[0] = dc
		if dcOnly {
			writeUniformGrayMCU8x8(dst, stride, f.width, f.height, mx, my, dcVal, outGray)
			return true
		}
		jpegIDCTLLM(&work.coeff, &work.ws, rowNZ, &work.yBlk[0])
		writeGrayMCU8x8(dst, stride, f.width, f.height, mx, my, &work.yBlk[0], outGray)
		return true
	}
	c0, c1, c2 := &f.comps[0], &f.comps[1], &f.comps[2]
	nY := c0.h * c0.v
	allYDC := true
	var yDCVal [4]uint8
	for bi := range nY {
		dc, rowNZ, dcOnly, dcVal := decodeJPEGBlock(br, &f.dcHuff[c0.dcTab], &f.acHuff[c0.acTab], &f.qt[c0.qtIdx], prevDC[0], &work.coeff)
		if br.err {
			return false
		}
		prevDC[0] = dc
		if dcOnly {
			yDCVal[bi] = dcVal
			fillBlockU8(&work.yBlk[bi], dcVal)
		} else {
			allYDC = false
			jpegIDCTLLM(&work.coeff, &work.ws, rowNZ, &work.yBlk[bi])
		}
	}
	dcCb, cbRowNZ, cbDCOnly, cbVal := decodeJPEGBlock(br, &f.dcHuff[c1.dcTab], &f.acHuff[c1.acTab], &f.qt[c1.qtIdx], prevDC[1], &work.coeff)
	if br.err {
		return false
	}
	prevDC[1] = dcCb
	if !cbDCOnly {
		jpegIDCTLLM(&work.coeff, &work.ws, cbRowNZ, &work.cbBlk)
	}
	dcCr, crRowNZ, crDCOnly, crVal := decodeJPEGBlock(br, &f.dcHuff[c2.dcTab], &f.acHuff[c2.acTab], &f.qt[c2.qtIdx], prevDC[2], &work.coeff)
	if br.err {
		return false
	}
	prevDC[2] = dcCr
	if !crDCOnly {
		jpegIDCTLLM(&work.coeff, &work.ws, crRowNZ, &work.crBlk)
	}
	if allYDC && cbDCOnly && crDCOnly {
		sameY := true
		for bi := 1; bi < nY; bi++ {
			if yDCVal[bi] != yDCVal[0] {
				sameY = false
				break
			}
		}
		if sameY {
			px := ycbcrPixelPack(yDCVal[0], ycbcrCrToR[crVal], ycbcrCbToG[cbVal]+ycbcrCrToG[crVal], ycbcrCbToB[cbVal])
			writeUniformColorMCU(dst, stride, f.width, f.height, mx, my, c0.h*8, c0.v*8, px)
			return true
		}
	}
	if cbDCOnly {
		fillBlockU8(&work.cbBlk, cbVal)
	}
	if crDCOnly {
		fillBlockU8(&work.crBlk, crVal)
	}
	switch {
	case c0.h == 2 && c0.v == 2:
		writeMCU420ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk, &work.cbBlk, &work.crBlk)
	case c0.h == 2 && c0.v == 1:
		writeMCU422ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk, &work.cbBlk, &work.crBlk)
	case c0.h == 1 && c0.v == 2:
		writeMCU440ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk, &work.cbBlk, &work.crBlk)
	default:
		writeMCU444ToRGBA8(dst, stride, f.width, f.height, mx, my, &work.yBlk[0], &work.cbBlk, &work.crBlk)
	}
	return true
}

// writeUniformGrayMCU8x8 将纯DC灰度8x8块按uint64批量铺入Gray8或RGBA8目标区域
// 入参: dst 目标缓冲, stride 行跨度, w/h 图像宽高, mx/my 块坐标, v 灰度值, outGray 是否单字节Gray8
func writeUniformGrayMCU8x8(dst []byte, stride, w, h, mx, my int, v uint8, outGray bool) {
	maxY := min(8, h-my)
	maxX := min(8, w-mx)
	if outGray {
		if maxX == 8 {
			w8 := uint64(v) * 0x0101010101010101
			for y := range maxY {
				binary.LittleEndian.PutUint64(dst[(my+y)*stride+mx:], w8)
			}
			return
		}
		for y := range maxY {
			row := dst[(my+y)*stride+mx : (my+y)*stride+mx+maxX]
			for x := range maxX {
				row[x] = v
			}
		}
		return
	}
	px := uint32(v)*0x010101 | 0xFF000000
	writeUniformColorMCU(dst, stride, w, h, mx, my, 8, 8, px)
}

// writeUniformColorMCU 将纯色打包RGBA8像素批量写入目标MCU矩形
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, mcuW/mcuH MCU宽高, px 打包RGBA8像素
func writeUniformColorMCU(dst []byte, stride, w, h, mx, my, mcuW, mcuH int, px uint32) {
	maxY := min(mcuH, h-my)
	maxX := min(mcuW, w-mx)
	pair := uint64(px) | uint64(px)<<32
	for y := range maxY {
		row := dst[(my+y)*stride+mx*4:]
		x := 0
		for ; x+2 <= maxX; x += 2 {
			binary.LittleEndian.PutUint64(row[x*4:], pair)
		}
		if x < maxX {
			binary.LittleEndian.PutUint32(row[x*4:], px)
		}
	}
}

// writeGrayMCU8x8 将8x8灰度块写入Gray8或RGBA8目标缓冲
// 入参: dst 目标缓冲, stride 行跨度, w/h 图像宽高, mx/my 块坐标, blk 灰度8x8块, outGray 是否单字节Gray8
func writeGrayMCU8x8(dst []byte, stride, w, h, mx, my int, blk *[64]uint8, outGray bool) {
	maxY := min(8, h-my)
	maxX := min(8, w-mx)
	if outGray {
		if maxX == 8 {
			for y := range maxY {
				copy(dst[(my+y)*stride+mx:(my+y)*stride+mx+8], blk[y*8:y*8+8])
			}
			return
		}
		for y := range maxY {
			copy(dst[(my+y)*stride+mx:(my+y)*stride+mx+maxX], blk[y*8:y*8+maxX])
		}
		return
	}
	if maxX == 8 {
		for y := range maxY {
			s := blk[y*8 : y*8+8]
			d := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+8)*4]
			p0 := uint32(s[0])*0x010101 | 0xFF000000
			p1 := uint32(s[1])*0x010101 | 0xFF000000
			p2 := uint32(s[2])*0x010101 | 0xFF000000
			p3 := uint32(s[3])*0x010101 | 0xFF000000
			p4 := uint32(s[4])*0x010101 | 0xFF000000
			p5 := uint32(s[5])*0x010101 | 0xFF000000
			p6 := uint32(s[6])*0x010101 | 0xFF000000
			p7 := uint32(s[7])*0x010101 | 0xFF000000
			binary.LittleEndian.PutUint64(d[0:], uint64(p0)|uint64(p1)<<32)
			binary.LittleEndian.PutUint64(d[8:], uint64(p2)|uint64(p3)<<32)
			binary.LittleEndian.PutUint64(d[16:], uint64(p4)|uint64(p5)<<32)
			binary.LittleEndian.PutUint64(d[24:], uint64(p6)|uint64(p7)<<32)
		}
		return
	}
	for y := range maxY {
		s := blk[y*8:]
		d := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			binary.LittleEndian.PutUint32(d[x*4:], uint32(s[x])*0x010101|0xFF000000)
		}
	}
}

// writeMCU420ToRGBA8 将4:2:0的16x16 MCU按2x2色度共享通过AVX2/NEON或查表高速直出不透明RGBA8
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, yBlk 四个8x8亮度块, cbBlk/crBlk 8x8色度块
func writeMCU420ToRGBA8(dst []byte, stride, w, h, mx, my int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8) {
	if mx+16 <= w && my+16 <= h {
		if simdHasAVX2 || simdHasNEON {
			simdJPEGMCU420ToRGBA(dst[my*stride+mx*4:], stride, yBlk, cbBlk, crBlk)
			return
		}
		crRTab := &ycbcrCrToR
		cbGTab := &ycbcrCbToG
		crGTab := &ycbcrCrToG
		cbBTab := &ycbcrCbToB
		for cy := range 8 {
			ySub := (cy >> 2) * 2
			yRowInBlk := (cy & 3) * 16
			yl0 := yBlk[ySub][yRowInBlk : yRowInBlk+8]
			yl1 := yBlk[ySub][yRowInBlk+8 : yRowInBlk+16]
			yr0 := yBlk[ySub+1][yRowInBlk : yRowInBlk+8]
			yr1 := yBlk[ySub+1][yRowInBlk+8 : yRowInBlk+16]
			cbRow := cbBlk[cy*8 : cy*8+8]
			crRow := crBlk[cy*8 : cy*8+8]
			d0 := dst[(my+cy*2)*stride+mx*4 : (my+cy*2)*stride+(mx+16)*4]
			d1 := dst[(my+cy*2+1)*stride+mx*4 : (my+cy*2+1)*stride+(mx+16)*4]
			for cx := range 4 {
				cb, cr := cbRow[cx], crRow[cx]
				crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
				lx := cx * 2
				do := cx * 8
				p00 := ycbcrPixelPack(yl0[lx], crR, cbcrG, cbB)
				p01 := ycbcrPixelPack(yl0[lx+1], crR, cbcrG, cbB)
				p10 := ycbcrPixelPack(yl1[lx], crR, cbcrG, cbB)
				p11 := ycbcrPixelPack(yl1[lx+1], crR, cbcrG, cbB)
				binary.LittleEndian.PutUint64(d0[do:], uint64(p00)|uint64(p01)<<32)
				binary.LittleEndian.PutUint64(d1[do:], uint64(p10)|uint64(p11)<<32)
			}
			for cx := range 4 {
				cb, cr := cbRow[cx+4], crRow[cx+4]
				crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
				lx := cx * 2
				do := 32 + cx*8
				p00 := ycbcrPixelPack(yr0[lx], crR, cbcrG, cbB)
				p01 := ycbcrPixelPack(yr0[lx+1], crR, cbcrG, cbB)
				p10 := ycbcrPixelPack(yr1[lx], crR, cbcrG, cbB)
				p11 := ycbcrPixelPack(yr1[lx+1], crR, cbcrG, cbB)
				binary.LittleEndian.PutUint64(d0[do:], uint64(p00)|uint64(p01)<<32)
				binary.LittleEndian.PutUint64(d1[do:], uint64(p10)|uint64(p11)<<32)
			}
		}
		return
	}
	maxY := min(16, h-my)
	maxX := min(16, w-mx)
	if maxX == 16 && (simdHasAVX2 || simdHasNEON) {
		var y0, y1 [16]byte
		y := 0
		for ; y+2 <= maxY; y += 2 {
			cy := y >> 1
			ySub := (cy >> 2) * 2
			yRowInBlk := (cy & 3) * 16
			copy(y0[:8], yBlk[ySub][yRowInBlk:yRowInBlk+8])
			copy(y0[8:], yBlk[ySub+1][yRowInBlk:yRowInBlk+8])
			copy(y1[:8], yBlk[ySub][yRowInBlk+8:yRowInBlk+16])
			copy(y1[8:], yBlk[ySub+1][yRowInBlk+8:yRowInBlk+16])
			cbRow := cbBlk[cy*8 : cy*8+8]
			crRow := crBlk[cy*8 : cy*8+8]
			d0 := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+16)*4]
			d1 := dst[(my+y+1)*stride+mx*4 : (my+y+1)*stride+(mx+16)*4]
			simdYCbCr420DualRowToRGBA(d0, d1, y0[:], y1[:], cbRow, crRow, 8)
		}
		if y < maxY {
			cy := y >> 1
			ySub := (cy >> 2) * 2
			yRowInBlk := (cy & 3) * 16
			copy(y0[:8], yBlk[ySub][yRowInBlk:yRowInBlk+8])
			copy(y0[8:], yBlk[ySub+1][yRowInBlk:yRowInBlk+8])
			cbRow := cbBlk[cy*8 : cy*8+8]
			crRow := crBlk[cy*8 : cy*8+8]
			d0 := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+16)*4]
			simdYCbCr42xRowToRGBA(d0, y0[:], cbRow, crRow, 8)
		}
		return
	}
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	for y := range maxY {
		cy := y >> 1
		ySubRow := (y >> 3) * 2
		yOff := (y & 7) * 8
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			bi := ySubRow + (x >> 3)
			ci := cy*8 + (x >> 1)
			cb, cr := cbBlk[ci], crBlk[ci]
			yv := yBlk[bi][yOff+(x&7)]
			binary.LittleEndian.PutUint32(dRow[x*4:], ycbcrPixelPack(yv, crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		}
	}
}

// writeMCU422ToRGBA8 将4:2:2的16x8 MCU按2x1色度共享查表高速直出不透明RGBA8
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, yBlk 两个8x8亮度块, cbBlk/crBlk 8x8色度块
func writeMCU422ToRGBA8(dst []byte, stride, w, h, mx, my int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8) {
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	if mx+16 <= w && my+8 <= h {
		for y := range 8 {
			yl := yBlk[0][y*8 : y*8+8]
			yr := yBlk[1][y*8 : y*8+8]
			cbRow := cbBlk[y*8 : y*8+8]
			crRow := crBlk[y*8 : y*8+8]
			dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+16)*4]
			for cx := range 4 {
				cb, cr := cbRow[cx], crRow[cx]
				crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
				lx := cx * 2
				p0 := ycbcrPixelPack(yl[lx], crR, cbcrG, cbB)
				p1 := ycbcrPixelPack(yl[lx+1], crR, cbcrG, cbB)
				binary.LittleEndian.PutUint64(dRow[cx*8:], uint64(p0)|uint64(p1)<<32)
			}
			for cx := range 4 {
				cb, cr := cbRow[cx+4], crRow[cx+4]
				crR, cbcrG, cbB := crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]
				lx := cx * 2
				p0 := ycbcrPixelPack(yr[lx], crR, cbcrG, cbB)
				p1 := ycbcrPixelPack(yr[lx+1], crR, cbcrG, cbB)
				binary.LittleEndian.PutUint64(dRow[32+cx*8:], uint64(p0)|uint64(p1)<<32)
			}
		}
		return
	}
	maxY := min(8, h-my)
	maxX := min(16, w-mx)
	for y := range maxY {
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			ci := y*8 + (x >> 1)
			cb, cr := cbBlk[ci], crBlk[ci]
			yv := yBlk[x>>3][y*8+(x&7)]
			binary.LittleEndian.PutUint32(dRow[x*4:], ycbcrPixelPack(yv, crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		}
	}
}

// writeMCU440ToRGBA8 将4:4:0的8x16 MCU按1x2色度共享查表高速直出不透明RGBA8
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, yBlk 两个8x8亮度块, cbBlk/crBlk 8x8色度块
func writeMCU440ToRGBA8(dst []byte, stride, w, h, mx, my int, yBlk *[4][64]uint8, cbBlk, crBlk *[64]uint8) {
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	if mx+8 <= w && my+16 <= h {
		for cy := range 8 {
			bi := cy >> 2
			rOff := (cy & 3) * 16
			y0 := yBlk[bi][rOff : rOff+8]
			y1 := yBlk[bi][rOff+8 : rOff+16]
			cbRow := cbBlk[cy*8 : cy*8+8]
			crRow := crBlk[cy*8 : cy*8+8]
			d0 := dst[(my+cy*2)*stride+mx*4 : (my+cy*2)*stride+(mx+8)*4]
			d1 := dst[(my+cy*2+1)*stride+mx*4 : (my+cy*2+1)*stride+(mx+8)*4]
			for x := 0; x < 8; x += 2 {
				cb0, cr0 := cbRow[x], crRow[x]
				crR0, cbcrG0, cbB0 := crRTab[cr0], cbGTab[cb0]+crGTab[cr0], cbBTab[cb0]
				cb1, cr1 := cbRow[x+1], crRow[x+1]
				crR1, cbcrG1, cbB1 := crRTab[cr1], cbGTab[cb1]+crGTab[cr1], cbBTab[cb1]
				p00 := ycbcrPixelPack(y0[x], crR0, cbcrG0, cbB0)
				p01 := ycbcrPixelPack(y0[x+1], crR1, cbcrG1, cbB1)
				p10 := ycbcrPixelPack(y1[x], crR0, cbcrG0, cbB0)
				p11 := ycbcrPixelPack(y1[x+1], crR1, cbcrG1, cbB1)
				binary.LittleEndian.PutUint64(d0[x*4:], uint64(p00)|uint64(p01)<<32)
				binary.LittleEndian.PutUint64(d1[x*4:], uint64(p10)|uint64(p11)<<32)
			}
		}
		return
	}
	maxY := min(16, h-my)
	maxX := min(8, w-mx)
	for y := range maxY {
		bi := y >> 3
		yOff := (y & 7) * 8
		cOff := (y >> 1) * 8
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			cb, cr := cbBlk[cOff+x], crBlk[cOff+x]
			yv := yBlk[bi][yOff+x]
			binary.LittleEndian.PutUint32(dRow[x*4:], ycbcrPixelPack(yv, crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		}
	}
}

// writeMCU444ToRGBA8 将4:4:4的8x8 MCU按2像素批量打包高速直出不透明RGBA8
// 入参: dst 目标RGBA8缓冲, stride 行跨度, w/h 图像宽高, mx/my MCU坐标, yBlk/cbBlk/crBlk 8x8分量块
func writeMCU444ToRGBA8(dst []byte, stride, w, h, mx, my int, yBlk, cbBlk, crBlk *[64]uint8) {
	crRTab := &ycbcrCrToR
	cbGTab := &ycbcrCbToG
	crGTab := &ycbcrCrToG
	cbBTab := &ycbcrCbToB
	if mx+8 <= w && my+8 <= h {
		for y := range 8 {
			off := y * 8
			yr := yBlk[off : off+8]
			cbr := cbBlk[off : off+8]
			crr := crBlk[off : off+8]
			dRow := dst[(my+y)*stride+mx*4 : (my+y)*stride+(mx+8)*4]
			for x := 0; x < 8; x += 2 {
				cb0, cr0 := cbr[x], crr[x]
				cb1, cr1 := cbr[x+1], crr[x+1]
				p0 := ycbcrPixelPack(yr[x], crRTab[cr0], cbGTab[cb0]+crGTab[cr0], cbBTab[cb0])
				p1 := ycbcrPixelPack(yr[x+1], crRTab[cr1], cbGTab[cb1]+crGTab[cr1], cbBTab[cb1])
				binary.LittleEndian.PutUint64(dRow[x*4:], uint64(p0)|uint64(p1)<<32)
			}
		}
		return
	}
	maxY := min(8, h-my)
	maxX := min(8, w-mx)
	for y := range maxY {
		off := y * 8
		dRow := dst[(my+y)*stride+mx*4:]
		for x := range maxX {
			cb, cr := cbBlk[off+x], crBlk[off+x]
			binary.LittleEndian.PutUint32(dRow[x*4:], ycbcrPixelPack(yBlk[off+x], crRTab[cr], cbGTab[cb]+crGTab[cr], cbBTab[cb]))
		}
	}
}
