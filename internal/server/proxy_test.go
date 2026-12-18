package server

import (
	"context"
	"encoding/binary"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

func TestBuildAndParseDNSAResponse(t *testing.T) {
	req, id, err := buildDNSAQuery("chatgpt.com")
	if err != nil {
		t.Fatalf("buildDNSAQuery: %v", err)
	}

	// Synthesize a realistic DNS reply containing:
	// 1) loopback 127.0.0.1 (must be filtered out)
	// 2) CNAME record (must be skipped)
	// 3) real A record 104.18.32.47 using a 0xC00C compression pointer
	resp := make([]byte, 0, 128)
	hdr := make([]byte, 12)
	binary.BigEndian.PutUint16(hdr[0:2], id)
	binary.BigEndian.PutUint16(hdr[2:4], 0x8180) // standard response, no error
	binary.BigEndian.PutUint16(hdr[4:6], 1)      // QDCOUNT=1
	binary.BigEndian.PutUint16(hdr[6:8], 3)      // ANCOUNT=3
	resp = append(resp, hdr...)
	resp = append(resp, req[12:]...) // echo question section

	// Answer 1: compressed name 0xC00C, A, IN, TTL=60, 127.0.0.1 (filtered)
	resp = append(resp, 0xc0, 0x0c, 0, 1, 0, 1, 0, 0, 0, 60, 0, 4, 127, 0, 0, 1)
	// Answer 2: CNAME (type 5), IN, rdata = 2 bytes compressed ptr
	resp = append(resp, 0xc0, 0x0c, 0, 5, 0, 1, 0, 0, 0, 60, 0, 2, 0xc0, 0x0c)
	// Answer 3: A record 104.18.32.47
	resp = append(resp, 0xc0, 0x0c, 0, 1, 0, 1, 0, 0, 0, 60, 0, 4, 104, 18, 32, 47)

	ips, err := parseDNSAResponse(resp, id)
	if err != nil {
		t.Fatalf("parseDNSAResponse: %v", err)
	}
	if len(ips) != 1 || ips[0] != "104.18.32.47" {
		t.Fatalf("got ips=%v, want [104.18.32.47]", ips)
	}
}

func TestBrowserProxyForwardsChatGPTWhileKeepingSkydiveLocal(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if xff := r.Header.Get("X-Forwarded-For"); xff != "" {
			http.Error(w, "unexpected X-Forwarded-For: "+xff, http.StatusBadRequest)
			return
		}
		w.Header().Set("Alt-Svc", `h3=":443"; ma=86400`)
		switch r.URL.Path {
		case "/":
			w.Header().Set("Content-Type", "text/html")
			_, _ = w.Write([]byte("<html>real-chatgpt</html>"))
		case "/v1/initialize":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"source":"upstream-statsig"}`))
		case "/backend-api/f/conversation":
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			_, _ = w.Write([]byte("data: chunk1\n\n"))
			if flusher != nil {
				flusher.Flush()
			}
			_, _ = w.Write([]byte("data: chunk2\n\n"))
		default:
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("upstream:" + r.URL.Path))
		}
	}))
	defer upstream.Close()

	u, err := url.Parse(upstream.URL)
	if err != nil {
		t.Fatalf("url.Parse: %v", err)
	}

	srv, err := New(Config{
		ProxyUpstream:   true,
		testUpstreamURL: u,
	})
	if err != nil {
		t.Fatalf("server.New: %v", err)
	}
	defer srv.Close()

	handler := srv.Handler()

	// 1. Browser GET https://chatgpt.com/ -> proxied upstream, Alt-Svc stripped.
	req := httptest.NewRequest(http.MethodGet, "https://chatgpt.com/", nil)
	req.Host = "chatgpt.com"
	req.Header.Set("User-Agent", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/131.0.0.0 Safari/537.36")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || !strings.Contains(rec.Body.String(), "real-chatgpt") {
		t.Fatalf("browser GET /: code=%d body=%q", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get("Alt-Svc"); got != "" {
		t.Fatalf("Alt-Svc was not stripped: %q", got)
	}

	// 2. Browser SSE stream POST /backend-api/f/conversation -> proxied upstream cleanly.
	reqSSE := httptest.NewRequest(http.MethodPost, "https://chatgpt.com/backend-api/f/conversation", strings.NewReader(`{}`))
	reqSSE.Host = "chatgpt.com"
	reqSSE.Header.Set("User-Agent", "Mozilla/5.0 Chrome/131.0.0.0")
	recSSE := httptest.NewRecorder()
	handler.ServeHTTP(recSSE, reqSSE)
	if recSSE.Code != http.StatusOK || !strings.Contains(recSSE.Body.String(), "data: chunk2") {
		t.Fatalf("browser SSE: code=%d body=%q", recSSE.Code, recSSE.Body.String())
	}

	// 3. Browser POST ab.chatgpt.com/v1/initialize -> proxied upstream.
	reqBrowserInit := httptest.NewRequest(http.MethodPost, "https://ab.chatgpt.com/v1/initialize", strings.NewReader(`{}`))
	reqBrowserInit.Host = "ab.chatgpt.com"
	reqBrowserInit.Header.Set("User-Agent", "Mozilla/5.0 Chrome/131.0.0.0")
	recBrowserInit := httptest.NewRecorder()
	handler.ServeHTTP(recBrowserInit, reqBrowserInit)
	if recBrowserInit.Code != http.StatusOK || !strings.Contains(recBrowserInit.Body.String(), "upstream-statsig") {
		t.Fatalf("browser /v1/initialize: code=%d body=%q", recBrowserInit.Code, recBrowserInit.Body.String())
	}

	// 4. Skydive POST ab.chatgpt.com/v1/initialize -> handled LOCALLY by emulator!
	reqSkyInit := httptest.NewRequest(http.MethodPost, "https://ab.chatgpt.com/v1/initialize", strings.NewReader(`{}`))
	reqSkyInit.Host = "ab.chatgpt.com"
	reqSkyInit.Header.Set("User-Agent", "Skydive/1002552 CFNetwork/1568.100.1 Darwin/26.7.3")
	recSkyInit := httptest.NewRecorder()
	handler.ServeHTTP(recSkyInit, reqSkyInit)
	if recSkyInit.Code != http.StatusOK || !strings.Contains(recSkyInit.Body.String(), "feature_gates") {
		t.Fatalf("skydive /v1/initialize: code=%d body=%q", recSkyInit.Code, recSkyInit.Body.String())
	}

	// 5. Skydive GET /backend-api/tbo/primary -> ALWAYS local.
	reqTBO := httptest.NewRequest(http.MethodGet, "https://chatgpt.com/backend-api/tbo/primary", nil)
	reqTBO.Host = "chatgpt.com"
	reqTBO.Header.Set("User-Agent", "Skydive/1002552 CFNetwork/1568.100.1")
	recTBO := httptest.NewRecorder()
	handler.ServeHTTP(recTBO, reqTBO)
	if recTBO.Code != http.StatusOK || strings.Contains(recTBO.Body.String(), "upstream:") {
		t.Fatalf("skydive /backend-api/tbo/primary: code=%d body=%q", recTBO.Code, recTBO.Body.String())
	}

	// 5b. Skydive POST /v1/sdk_exception -> ALWAYS local 202 (no telemetry leak).
	reqExc := httptest.NewRequest(http.MethodPost, "https://ab.chatgpt.com/v1/sdk_exception", strings.NewReader(`{"exception":"test"}`))
	reqExc.Host = "ab.chatgpt.com"
	reqExc.Header.Set("User-Agent", "Skydive/1002552 CFNetwork/1568.100.1")
	recExc := httptest.NewRecorder()
	handler.ServeHTTP(recExc, reqExc)
	if recExc.Code != http.StatusAccepted {
		t.Fatalf("skydive /v1/sdk_exception: code=%d body=%q, want 202", recExc.Code, recExc.Body.String())
	}

	// 6. Disallowed Host must NEVER be proxied (not an open proxy).
	reqEvil := httptest.NewRequest(http.MethodGet, "https://evil.example.com/", nil)
	reqEvil.Host = "evil.example.com"
	reqEvil.Header.Set("User-Agent", "Mozilla/5.0 Chrome/131.0.0.0")
	recEvil := httptest.NewRecorder()
	handler.ServeHTTP(recEvil, reqEvil)
	if recEvil.Code != http.StatusNotFound {
		t.Fatalf("disallowed host status=%d body=%q, want 404", recEvil.Code, recEvil.Body.String())
	}

	// Sanity-check real directDNSResolver lookup (skip if offline).
	r := newDirectDNSResolver(nil)
	if ips, err := r.LookupIPv4(context.Background(), "chatgpt.com"); err == nil {
		for _, ip := range ips {
			if strings.HasPrefix(ip, "127.") {
				t.Fatalf("directDNSResolver returned loopback IP %s", ip)
			}
		}
	}
	_ = io.EOF
}
