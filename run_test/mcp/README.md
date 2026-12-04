# Gin 框架学习文档

Gin 是一个用 Go 语言编写的高性能 HTTP Web 框架。它提供了类似 Martini 的 API，但性能更优，最高可比 Martini 快 40 倍，这得益于其基于 httprouter 的路由实现。Gin 适合用于构建 REST API、Web 应用和微服务。

## 环境准备

- Go 版本：Gin 要求 Go 1.25 及以上版本
- 确认 Go 已加入 `PATH`，可在终端中正常使用

## 安装

在代码中导入 Gin 后，Go 会在构建时自动拉取依赖：

```go
import "github.com/gin-gonic/gin"
```

也可通过命令显式添加：

```sh
go get -u github.com/gin-gonic/gin
```

## 快速开始

创建项目目录并初始化 Go 模块：

```sh
mkdir gin-quickstart && cd gin-quickstart
go mod init gin-quickstart
```

创建 `main.go`：

```go
package main

import (
	"net/http"

	"github.com/gin-gonic/gin"
)

func main() {
	// 创建带默认中间件（日志、恢复）的 Gin 路由
	r := gin.Default()

	// 定义一个简单的 GET 端点
	r.GET("/ping", func(c *gin.Context) {
		c.JSON(http.StatusOK, gin.H{
			"message": "pong",
		})
	})

	// 启动服务器，默认监听 0.0.0.0:8080
	if err := r.Run(); err != nil {
		panic(err)
	}
}
```

## 启动方式

```sh
go run main.go
```

启动后访问 `http://localhost:8080/ping`，应返回：

```json
{"message":"pong"}
```

## 主要功能

- **零分配路由**：路由匹配几乎不产生堆内存分配，内存效率高
- **高性能**：基准测试中优于多数 Go Web 框架
- **中间件支持**：可扩展的中间件系统，用于鉴权、日志、CORS 等
- **崩溃恢复**：内置 Recovery 中间件，防止 panic 导致服务崩溃
- **JSON 校验**：自动完成请求/响应的 JSON 绑定与校验
- **路由分组**：将相关路由组织在一起，并统一应用中间件
- **错误管理**：集中式错误处理与日志
- **内置渲染**：支持 JSON、XML、HTML 模板等多种输出格式
- **可扩展**：拥有丰富的社区中间件与插件生态

## 目录说明

Gin 本身不强制项目结构，推荐采用 Go 社区的标准项目布局，便于团队协作与长期维护：

```
myapp/
├── cmd/
│   └── api/
│       └── main.go          # 应用入口，仅负责装配与启动
├── internal/                # 私有应用代码，外部不可导入
│   ├── user/                # 用户模块
│   │   ├── handler.go       # HTTP 处理器
│   │   ├── service.go       # 业务逻辑
│   │   ├── repository.go    # 数据访问
│   │   ├── model.go         # 实体定义
│   │   └── ports.go         # 模块对外接口契约
│   ├── order/               # 订单模块（结构同上）
│   └── platform/            # 共享基础设施（非业务域）
│       ├── database/        # 数据库连接
│       ├── auth/            # 鉴权
│       └── middleware/      # 公共中间件
├── pkg/                     # 可被外部项目导入的公共库
│   └── httputil/            # HTTP 工具函数
├── config/                  # 配置文件
├── api/                     # API 文档
└── go.mod                   # Go 模块定义
```

说明：

- `cmd/` 存放各可执行程序的入口，目录名与最终可执行文件名保持一致
- `internal/` 存放不希望被外部导入的私有代码，Go 编译器会强制限制外部引用
- `pkg/` 存放可供其他项目安全导入的公共库
- 业务模块按领域（user、order 等）组织，每个模块包含完整的 handler / service / repository / model，形成纵向切片
- `platform/` 存放基础设施代码，业务模块依赖它，反之不成立

## 验证方式

1. 启动服务后，使用浏览器或 `curl` 访问健康检查端点：

   ```sh
   curl http://localhost:8080/ping
   ```

   预期返回 `{"message":"pong"}`。

2. 运行单元测试（如有）：

   ```sh
   go test ./...
   ```

3. 检查模块依赖是否正常：

   ```sh
   go mod tidy
   go build ./...
   ```

## 延伸阅读

- Gin 官方文档：https://gin-gonic.com
- Gin 示例仓库：https://github.com/gin-gonic/examples
- Go 官方教程：Developing a RESTful API with Go and Gin
