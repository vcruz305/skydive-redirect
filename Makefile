BINARY      := skydive-redirect
PKG         := ./cmd/skydive-redirect
VERSION     ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
COMMIT      ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo none)
BUILD_DATE  ?= $(shell date -u +%Y-%m-%dT%H:%M:%SZ)
LDFLAGS     := -s -w -X main.version=$(VERSION) -X main.commit=$(COMMIT) -X main.buildDate=$(BUILD_DATE)
PREFIX      ?= /usr/local

.PHONY: build test vet fmt install dist clean

build:
	go build -ldflags "$(LDFLAGS)" -o $(BINARY) $(PKG)

test:
	go test -race -count=1 ./...

vet:
	go vet ./...

fmt:
	gofmt -w .

install: build
	install -d "$(PREFIX)/bin"
	install -m 0755 $(BINARY) "$(PREFIX)/bin/$(BINARY)"

dist:
	mkdir -p dist
	CGO_ENABLED=1 GOOS=darwin GOARCH=arm64 go build -ldflags "$(LDFLAGS)" -o dist/$(BINARY)-darwin-arm64 $(PKG)
	tar -C dist -czf dist/$(BINARY)_$(VERSION)_darwin_arm64.tar.gz $(BINARY)-darwin-arm64
	CGO_ENABLED=1 GOOS=darwin GOARCH=amd64 CGO_CFLAGS="-arch x86_64" CGO_LDFLAGS="-arch x86_64" go build -ldflags "$(LDFLAGS)" -o dist/$(BINARY)-darwin-amd64 $(PKG)
	tar -C dist -czf dist/$(BINARY)_$(VERSION)_darwin_amd64.tar.gz $(BINARY)-darwin-amd64
	cd dist && shasum -a 256 *.tar.gz > SHA256SUMS.txt

clean:
	rm -rf $(BINARY) dist
