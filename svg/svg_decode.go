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

package svg

import (
	"bytes"
	"context"
	"encoding/xml"
	"io"
	"strings"

	"github.com/xiaoqidun/gfxgo"
)

// Document 表示解析后的只读不可变SVG文档树与视口元数据，支持并发按不同选项重复构建场景
type Document struct {
	width               float64
	height              float64
	viewBox             gfxgo.Rect
	hasViewBox          bool
	preserveAspectRatio string
	root                *svgNode
	defs                map[string]*svgNode
	rules               []cssRule
	ruleIndex           cssRuleIndex
	dpi                 float64
	defaultW            float64
	defaultH            float64
}

// svgNode 保存解析后的单个SVG元素及其属性、内联样式、文本与子节点
type svgNode struct {
	tag      string
	id       string
	classes  []string
	attrs    map[string]string
	inline   map[string]string
	text     string
	rawXML   []byte
	children []*svgNode
}

// parseSVGDocument 流式解析SVG XML文档为只读Document对象并索引全部id定义与样式规则
// 入参: ctx 取消Context, r SVG输入流, opts 解析选项
// 返回: *Document 已解析文档, error 解析或取消错误
func parseSVGDocument(ctx context.Context, r io.Reader, opts DecodeOptions) (*Document, error) {
	if r == nil {
		return nil, gfxgo.ErrInvalid
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dpi := opts.DPI
	if dpi <= 0 {
		dpi = 96
	}
	defW, defH := opts.DefaultWidth, opts.DefaultHeight
	if defW <= 0 {
		defW = 300
	}
	if defH <= 0 {
		defH = 150
	}
	dec := xml.NewDecoder(r)
	dec.Entity = xml.HTMLEntity
	doc := &Document{
		defs:     make(map[string]*svgNode),
		dpi:      dpi,
		defaultW: defW,
		defaultH: defH,
	}
	var stack []*svgNode
	var rawBufs []*bytes.Buffer
	tokenCount := 0
	for {
		tokenCount++
		if tokenCount&255 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		tok, err := dec.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		switch t := tok.(type) {
		case xml.StartElement:
			tag := strings.ToLower(t.Name.Local)
			node := &svgNode{tag: tag}
			if len(t.Attr) > 0 {
				node.attrs = make(map[string]string, len(t.Attr))
			}
			for _, a := range t.Attr {
				name := strings.ToLower(a.Name.Local)
				if name == "href" && a.Name.Space != "" {
					if _, exists := node.attrs["href"]; !exists {
						node.attrs["href"] = a.Value
					}
					continue
				}
				node.attrs[name] = a.Value
			}
			if id := strings.TrimSpace(node.attrs["id"]); id != "" {
				node.id = id
				if _, exists := doc.defs[id]; !exists {
					doc.defs[id] = node
				}
			}
			if cls := strings.TrimSpace(node.attrs["class"]); cls != "" {
				node.classes = strings.Fields(cls)
			}
			if st := node.attrs["style"]; st != "" {
				node.inline = parseInlineStyle(st)
			}
			if len(rawBufs) > 0 {
				writeXMLStartTag(rawBufs[len(rawBufs)-1], t)
			}
			if len(stack) == 0 {
				if doc.root == nil && tag == "svg" {
					doc.root = node
				}
			} else {
				parent := stack[len(stack)-1]
				parent.children = append(parent.children, node)
			}
			stack = append(stack, node)
			if tag == "filter" || tag == "foreignobject" {
				rawBufs = append(rawBufs, &bytes.Buffer{})
			}
		case xml.CharData:
			if len(rawBufs) > 0 {
				_ = xml.EscapeText(rawBufs[len(rawBufs)-1], t)
			}
			if len(stack) > 0 {
				top := stack[len(stack)-1]
				if top.tag == "style" {
					top.text += string(t)
				} else if top.tag == "text" || top.tag == "tspan" || top.tag == "a" {
					top.children = append(top.children, &svgNode{tag: "#text", text: string(t)})
				}
			}
		case xml.EndElement:
			if len(stack) == 0 {
				continue
			}
			top := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if top.tag == "filter" || top.tag == "foreignobject" {
				if len(rawBufs) > 0 {
					buf := rawBufs[len(rawBufs)-1]
					rawBufs = rawBufs[:len(rawBufs)-1]
					top.rawXML = buf.Bytes()
					if len(rawBufs) > 0 {
						rawBufs[len(rawBufs)-1].Write(top.rawXML)
						writeXMLEndTag(rawBufs[len(rawBufs)-1], t)
					}
				}
			} else if len(rawBufs) > 0 {
				writeXMLEndTag(rawBufs[len(rawBufs)-1], t)
			}
			if top.tag == "style" && top.text != "" {
				parsed := parseCSSBlock(top.text, len(doc.rules))
				doc.rules = append(doc.rules, parsed...)
			}
		}
	}
	if doc.root == nil {
		return nil, gfxgo.ErrInvalid
	}
	if len(doc.rules) > 0 {
		doc.ruleIndex = buildCSSRuleIndex(doc.rules)
	}
	doc.resolveRootViewport()
	return doc, nil
}

// parseViewportLength 解析根视口宽高属性，空值或纯百分比时交由默认视口比例回退
// 入参: raw 宽高文本, ref 默认参考尺寸, dpi 分辨率
// 返回: float64 有效正尺寸, bool 是否显式有效
func parseViewportLength(raw string, ref, dpi float64) (float64, bool) {
	if raw == "" || strings.HasSuffix(raw, "%") {
		return 0, false
	}
	v, ok := parseLength(raw, ref, 16, dpi)
	if !ok || v <= 0 {
		return 0, false
	}
	return v, true
}

// writeXMLStartTag 将XML起始标签及属性转义写入目标缓冲
// 入参: buf 目标缓冲, start XML起始元素
func writeXMLStartTag(buf *bytes.Buffer, start xml.StartElement) {
	buf.WriteByte('<')
	buf.WriteString(start.Name.Local)
	for _, a := range start.Attr {
		buf.WriteByte(' ')
		buf.WriteString(a.Name.Local)
		buf.WriteString(`="`)
		_ = xml.EscapeText(buf, []byte(a.Value))
		buf.WriteByte('"')
	}
	buf.WriteByte('>')
}

// writeXMLEndTag 将XML闭合标签写入目标缓冲
// 入参: buf 目标缓冲, end XML结束元素
func writeXMLEndTag(buf *bytes.Buffer, end xml.EndElement) {
	buf.WriteString(`</`)
	buf.WriteString(end.Name.Local)
	buf.WriteByte('>')
}

// Width 返回文档解析后的逻辑视口宽度（单位为逻辑像素）
// 返回: float64 逻辑视口宽度
func (d *Document) Width() float64 {
	if d == nil {
		return 0
	}
	return d.width
}

// Height 返回文档解析后的逻辑视口高度（单位为逻辑像素）
// 返回: float64 逻辑视口高度
func (d *Document) Height() float64 {
	if d == nil {
		return 0
	}
	return d.height
}

// ViewBox 返回根SVG声明的viewBox视口矩形及是否存在标志
// 返回: gfxgo.Rect viewBox矩形, bool 是否显式声明
func (d *Document) ViewBox() (gfxgo.Rect, bool) {
	if d == nil {
		return gfxgo.Rect{}, false
	}
	return d.viewBox, d.hasViewBox
}

// PreserveAspectRatio 返回根SVG声明的preserveAspectRatio属性值
// 返回: string 纵横比对齐配置
func (d *Document) PreserveAspectRatio() string {
	if d == nil {
		return ""
	}
	return d.preserveAspectRatio
}

// resolveRootViewport 按W3C SVG规范计算根<svg>逻辑宽高、viewBox与纵横比模式
func (d *Document) resolveRootViewport() {
	root := d.root
	if vb, ok := parseViewBox(root.attrs["viewbox"]); ok {
		d.viewBox = vb
		d.hasViewBox = true
	}
	d.preserveAspectRatio = strings.TrimSpace(root.attrs["preserveaspectratio"])
	wRaw := strings.TrimSpace(root.attrs["width"])
	hRaw := strings.TrimSpace(root.attrs["height"])
	w, hasW := parseViewportLength(wRaw, d.defaultW, d.dpi)
	h, hasH := parseViewportLength(hRaw, d.defaultH, d.dpi)
	switch {
	case hasW && hasH:
		d.width, d.height = w, h
	case hasW && d.hasViewBox:
		d.width = w
		d.height = w * d.viewBox.Height() / d.viewBox.Width()
	case hasH && d.hasViewBox:
		d.height = h
		d.width = h * d.viewBox.Width() / d.viewBox.Height()
	case d.hasViewBox:
		d.width = d.viewBox.Width()
		d.height = d.viewBox.Height()
	default:
		if hasW {
			d.width = w
		} else {
			d.width = d.defaultW
		}
		if hasH {
			d.height = h
		} else {
			d.height = d.defaultH
		}
	}
}
