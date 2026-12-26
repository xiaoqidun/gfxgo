# GFXGo [![PkgGoDev](https://pkg.go.dev/badge/github.com/xiaoqidun/gfxgo)](https://pkg.go.dev/github.com/xiaoqidun/gfxgo)
极高性能、全平台、零依赖的纯 Go 通用图形引擎

# 实施标准
- 矢量格式：SVG 1.1、SVG 2 静态图形（.svg）
- 图像格式：PNG（ISO/IEC 15948）、JPEG（ISO/IEC 10918-1）
- 合成模型：Porter-Duff、W3C Compositing and Blending Level 2
- 色彩空间：sRGB、Linear sRGB、Display P3、Rec.2020、BT.2100（PQ、HLG）、Oklab（渐变插值）
- 压缩编码：DEFLATE（RFC 1951）、zlib（RFC 1950）

# 安装指南
```shell
go get -u github.com/xiaoqidun/gfxgo
```

# 应用案例
[OFDGo](https://github.com/xiaoqidun/ofdgo)、[PDFGo](https://github.com/xiaoqidun/pdfgo)、[XPSGo](https://github.com/xiaoqidun/xpsgo)、[OOXGo](https://github.com/xiaoqidun/ooxgo)：使用 GFXGo 实现 OFD、PDF、XPS、Office 中的矢量几何与页面渲染

# 绘制图像
```go
package main

import (
	"context"
	"image/png"
	"log"
	"os"

	"github.com/xiaoqidun/gfxgo"
)

func main() {
	ctx := context.Background()
	rec := gfxgo.NewRecorder()
	var card gfxgo.PathBuilder
	card.AddRoundRect(gfxgo.RectXYWH(24, 24, 352, 192), 20, 20)
	grad := gfxgo.LinearGradient(
		gfxgo.Pt(24, 24),
		gfxgo.Pt(376, 216),
		[]gfxgo.ColorStop{
			{Offset: 0, Color: gfxgo.RGBA8(37, 99, 235, 255)},
			{Offset: 1, Color: gfxgo.RGBA8(16, 185, 129, 255)},
		},
		gfxgo.SpreadPad,
	)
	rec.Fill(card.Build(), gfxgo.FillNonZero, grad)
	var ring gfxgo.PathBuilder
	ring.AddCircle(gfxgo.Pt(200, 120), 56)
	rec.Stroke(ring.Build(), gfxgo.StrokeStyle{
		Width: 8,
		Cap:   gfxgo.CapRound,
		Join:  gfxgo.JoinRound,
	}, gfxgo.Solid(gfxgo.RGBA8(255, 255, 255, 220)))
	img, err := gfxgo.RenderImage(ctx, rec.Finish(), 400, 240, gfxgo.RenderOptions{
		Background: new(gfxgo.White),
	})
	if err != nil {
		log.Fatal(err)
	}
	out, err := os.Create("test.png")
	if err != nil {
		log.Fatal(err)
	}
	if err := png.Encode(out, img); err != nil {
		out.Close()
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
```

# 导出矢量
```go
package main

import (
	"context"
	"log"
	"os"

	"github.com/xiaoqidun/gfxgo"
	"github.com/xiaoqidun/gfxgo/svg"
)

func main() {
	ctx := context.Background()
	rec := gfxgo.NewRecorder()
	var path gfxgo.PathBuilder
	path.AddRoundRect(gfxgo.RectXYWH(24, 24, 352, 192), 20, 20)
	rec.Fill(path.Build(), gfxgo.FillNonZero, gfxgo.Solid(gfxgo.RGBA8(37, 99, 235, 255)))
	out, err := os.Create("test.svg")
	if err != nil {
		log.Fatal(err)
	}
	if err := svg.Encode(ctx, rec.Finish(), out, svg.EncodeOptions{Width: 400, Height: 240}); err != nil {
		out.Close()
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
```

# 渲染矢量
```go
package main

import (
	"context"
	"image/png"
	"log"
	"math"
	"os"

	"github.com/xiaoqidun/gfxgo"
	"github.com/xiaoqidun/gfxgo/svg"
)

func main() {
	ctx := context.Background()
	file, err := os.Open("test.svg")
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()
	opts := svg.DecodeOptions{DefaultWidth: 800, DefaultHeight: 600}
	doc, err := svg.Parse(ctx, file, opts)
	if err != nil {
		log.Fatal(err)
	}
	scene, err := doc.BuildScene(ctx, opts)
	if err != nil {
		log.Fatal(err)
	}
	w := max(int(math.Ceil(doc.Width())), 1)
	h := max(int(math.Ceil(doc.Height())), 1)
	img, err := gfxgo.RenderImage(ctx, scene, w, h, gfxgo.RenderOptions{})
	if err != nil {
		log.Fatal(err)
	}
	out, err := os.Create("test.png")
	if err != nil {
		log.Fatal(err)
	}
	if err := png.Encode(out, img); err != nil {
		out.Close()
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
```

# 授权协议
本项目基于 [Apache License 2.0](https://github.com/xiaoqidun/gfxgo/blob/main/LICENSE) 协议开源，版权与署名声明详见 [NOTICE](https://github.com/xiaoqidun/gfxgo/blob/main/NOTICE) 文件