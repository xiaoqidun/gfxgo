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

// svgAttr 以紧凑键值结构存储单个SVG元素属性，避免每节点分配哈希表
type svgAttr struct {
	name  string
	value string
}

// svgNode 保存解析后的单个SVG元素及其父指针、紧凑属性切片、内联样式、文本与子节点
type svgNode struct {
	tag             string
	id              string
	classes         []string
	attrs           []svgAttr
	inline          map[string]string
	inlineImportant map[string]string
	text            string
	rawXML          []byte
	parent          *svgNode
	children        []*svgNode
}

// isXLinkNamespace 判断XML属性命名空间是否为XLink标准命名空间
// 入参: space XML属性命名空间
// 返回: bool 是否为XLink命名空间
func isXLinkNamespace(space string) bool {
	return space == "http://www.w3.org/1999/xlink" || strings.EqualFold(space, "xlink")
}

// isXMLNamespace 判断XML属性命名空间是否为XML保留命名空间
// 入参: space XML属性命名空间
// 返回: bool 是否为XML命名空间
func isXMLNamespace(space string) bool {
	return space == "xml" || space == "http://www.w3.org/XML/1998/namespace"
}

// parseSVGDocument 流式解析SVG XML文档为只读Document对象并索引全部id定义与样式规则
// 入参: ctx 取消上下文, r SVG输入流, opts 解析选项
// 返回: *Document 已解析文档, error 解析、限额或取消错误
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
	var styleBufs []*strings.Builder
	foreignDepth := 0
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
			if opts.Limits.MaxLayers > 0 && len(stack) >= opts.Limits.MaxLayers {
				return nil, gfxgo.ErrLimit
			}
			tag := strings.ToLower(t.Name.Local)
			node := &svgNode{tag: tag}
			if len(t.Attr) > 0 {
				node.attrs = make([]svgAttr, 0, len(t.Attr))
			}
			for _, a := range t.Attr {
				name := strings.ToLower(a.Name.Local)
				if a.Name.Space != "" {
					if isXLinkNamespace(a.Name.Space) && name == "href" {
						if !node.hasAttr("href") {
							node.attrs = append(node.attrs, svgAttr{name: "href", value: a.Value})
						}
						continue
					}
					if isXMLNamespace(a.Name.Space) {
						if name == "id" {
							if !node.hasAttr("id") {
								node.attrs = append(node.attrs, svgAttr{name: "id", value: a.Value})
							}
						} else if name == "space" || name == "lang" {
							node.setAttr("xml:"+name, a.Value)
						}
					}
					continue
				}
				node.setAttr(name, a.Value)
			}
			if id := strings.TrimSpace(node.attr("id")); id != "" {
				node.id = id
				if foreignDepth == 0 {
					if _, exists := doc.defs[id]; !exists {
						doc.defs[id] = node
					}
				}
			}
			if cls := strings.TrimSpace(node.attr("class")); cls != "" {
				node.classes = strings.Fields(cls)
			}
			if st := node.attr("style"); st != "" {
				node.inline, node.inlineImportant = parseStyleDecls(st)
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
				node.parent = parent
				parent.children = append(parent.children, node)
			}
			stack = append(stack, node)
			if tag == "foreignobject" {
				foreignDepth++
				rawBufs = append(rawBufs, &bytes.Buffer{})
			} else if tag == "filter" {
				rawBufs = append(rawBufs, &bytes.Buffer{})
			} else if tag == "style" {
				styleBufs = append(styleBufs, &strings.Builder{})
			}
		case xml.CharData:
			if len(rawBufs) > 0 {
				_ = xml.EscapeText(rawBufs[len(rawBufs)-1], t)
			}
			if len(stack) > 0 {
				top := stack[len(stack)-1]
				if top.tag == "style" && len(styleBufs) > 0 {
					_, _ = styleBufs[len(styleBufs)-1].Write(t)
				} else if foreignDepth == 0 && (top.tag == "text" || top.tag == "tspan" || top.tag == "a") {
					top.children = append(top.children, &svgNode{tag: "#text", text: string(t), parent: top})
				}
			}
		case xml.EndElement:
			if len(stack) == 0 {
				continue
			}
			top := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if top.tag == "foreignobject" {
				if foreignDepth > 0 {
					foreignDepth--
				}
				if len(rawBufs) > 0 {
					buf := rawBufs[len(rawBufs)-1]
					rawBufs = rawBufs[:len(rawBufs)-1]
					top.rawXML = buf.Bytes()
					if len(rawBufs) > 0 {
						rawBufs[len(rawBufs)-1].Write(top.rawXML)
						writeXMLEndTag(rawBufs[len(rawBufs)-1], t)
					}
				}
			} else if top.tag == "filter" {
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
			if top.tag == "style" && len(styleBufs) > 0 {
				sb := styleBufs[len(styleBufs)-1]
				styleBufs = styleBufs[:len(styleBufs)-1]
				if foreignDepth == 0 && sb.Len() > 0 {
					parsed := parseCSSBlock(sb.String(), len(doc.rules))
					doc.rules = append(doc.rules, parsed...)
				}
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

// writeXMLStartTag 将XML起始标签及去重后的局部属性转义写入目标缓冲（无命名空间属性优先）
// 入参: buf 目标缓冲, start XML起始元素
func writeXMLStartTag(buf *bytes.Buffer, start xml.StartElement) {
	buf.WriteByte('<')
	buf.WriteString(start.Name.Local)
	if len(start.Attr) > 0 {
		var plain map[string]struct{}
		for _, a := range start.Attr {
			if a.Name.Space != "" {
				plain = make(map[string]struct{}, len(start.Attr))
				break
			}
		}
		if plain != nil {
			for _, a := range start.Attr {
				if a.Name.Space == "" {
					plain[a.Name.Local] = struct{}{}
				}
			}
		}
		var seen map[string]struct{}
		if len(start.Attr) > 1 {
			seen = make(map[string]struct{}, len(start.Attr))
		}
		for _, a := range start.Attr {
			local := a.Name.Local
			if local == "" {
				continue
			}
			if a.Name.Space != "" && plain != nil {
				if _, hasPlain := plain[local]; hasPlain {
					continue
				}
			}
			if seen != nil {
				if _, dup := seen[local]; dup {
					continue
				}
				seen[local] = struct{}{}
			}
			buf.WriteByte(' ')
			buf.WriteString(local)
			buf.WriteString(`="`)
			_ = xml.EscapeText(buf, []byte(a.Value))
			buf.WriteByte('"')
		}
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

// resolveViewportDims 按W3C SVG规范依据指定DPI与默认尺寸计算根<svg>逻辑宽高
// 入参: root 根元素节点, viewBox 视图框, hasViewBox 是否声明视图框, dpi 分辨率, defaultW 默认宽, defaultH 默认高
// 返回: float64 逻辑宽度, float64 逻辑高度
func resolveViewportDims(root *svgNode, viewBox gfxgo.Rect, hasViewBox bool, dpi, defaultW, defaultH float64) (float64, float64) {
	wRaw := strings.TrimSpace(root.attr("width"))
	hRaw := strings.TrimSpace(root.attr("height"))
	w, hasW := parseViewportLength(wRaw, defaultW, dpi)
	h, hasH := parseViewportLength(hRaw, defaultH, dpi)
	switch {
	case hasW && hasH:
		return w, h
	case hasW && hasViewBox:
		return w, w * viewBox.Height() / viewBox.Width()
	case hasH && hasViewBox:
		return h * viewBox.Width() / viewBox.Height(), h
	case hasViewBox:
		return viewBox.Width(), viewBox.Height()
	default:
		if !hasW {
			w = defaultW
		}
		if !hasH {
			h = defaultH
		}
		return w, h
	}
}

// attr 按小写属性名线性查询紧凑属性切片，未命中返回空字符串
// 入参: name 小写属性名
// 返回: string 属性值
func (n *svgNode) attr(name string) string {
	for i := range n.attrs {
		if n.attrs[i].name == name {
			return n.attrs[i].value
		}
	}
	return ""
}

// hasAttr 判断紧凑属性切片中是否已存在指定小写属性名
// 入参: name 小写属性名
// 返回: bool 是否存在
func (n *svgNode) hasAttr(name string) bool {
	for i := range n.attrs {
		if n.attrs[i].name == name {
			return true
		}
	}
	return false
}

// setAttr 在紧凑属性切片中写入或覆盖指定小写属性
// 入参: name 小写属性名, value 属性值
func (n *svgNode) setAttr(name, value string) {
	for i := range n.attrs {
		if n.attrs[i].name == name {
			n.attrs[i].value = value
			return
		}
	}
	n.attrs = append(n.attrs, svgAttr{name: name, value: value})
}

// attrsMap 按需将紧凑属性切片转换为独立哈希表副本，供外部回调安全读取
// 返回: map[string]string 属性字典副本
func (n *svgNode) attrsMap() map[string]string {
	if len(n.attrs) == 0 {
		return nil
	}
	m := make(map[string]string, len(n.attrs))
	for i := range n.attrs {
		m[n.attrs[i].name] = n.attrs[i].value
	}
	return m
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
	if vb, ok := parseViewBox(root.attr("viewbox")); ok {
		d.viewBox = vb
		d.hasViewBox = true
	}
	d.preserveAspectRatio = strings.TrimSpace(root.attr("preserveaspectratio"))
	d.width, d.height = resolveViewportDims(root, d.viewBox, d.hasViewBox, d.dpi, d.defaultW, d.defaultH)
}
