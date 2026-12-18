package server

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/tls"
	"encoding/binary"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"
)

const (
	dnsQueryTimeout = 3 * time.Second
	dnsCacheTTL     = 60 * time.Second
	proxyDialTime   = 10 * time.Second
)

var allowedUpstreamHosts = map[string]struct{}{
	"chatgpt.com":    {},
	"ab.chatgpt.com": {},
}

// isAllowedUpstreamHost returns the canonical host (lowercase, port stripped)
// when rawHost is one of the domains redirected to 127.0.0.1 by local routing.
// Restricting the allowlist ensures the emulator never acts as an open proxy.
func isAllowedUpstreamHost(rawHost string) (string, bool) {
	h := strings.TrimSpace(rawHost)
	if h == "" {
		return "", false
	}
	if hostOnly, _, err := net.SplitHostPort(h); err == nil {
		h = hostOnly
	}
	h = strings.TrimSuffix(strings.ToLower(h), ".")
	_, ok := allowedUpstreamHosts[h]
	return h, ok
}

// isBrowserRequest distinguishes web browsers (Chrome, Safari, Firefox, Arc)
// from Skydive.app (macOS URLSession / CFNetwork). On endpoints shared by both
// apps (such as /v1/initialize, /ces/v1/rgstr, /backend-api/wham/usage, and
// /robots.txt), browser traffic is proxied to real chatgpt.com while Skydive
// traffic continues hitting the local emulator handlers.
func isBrowserRequest(r *http.Request) bool {
	ua := r.Header.Get("User-Agent")
	if strings.Contains(ua, "Mozilla/") {
		return true
	}
	if r.Header.Get("Sec-Fetch-Mode") != "" ||
		r.Header.Get("Sec-Fetch-Site") != "" ||
		r.Header.Get("Sec-Ch-Ua") != "" {
		return true
	}
	origin := strings.ToLower(strings.TrimSpace(r.Header.Get("Origin")))
	if origin == "https://chatgpt.com" || origin == "https://ab.chatgpt.com" {
		return true
	}
	ref := strings.ToLower(strings.TrimSpace(r.Header.Get("Referer")))
	if strings.HasPrefix(ref, "https://chatgpt.com/") || ref == "https://chatgpt.com" {
		return true
	}
	return false
}

// directDNSResolver performs raw UDP DNS A-record queries directly against
// upstream DNS servers, completely bypassing /etc/hosts (which maps
// chatgpt.com and ab.chatgpt.com to 127.0.0.1 / ::1 during local routing).
type directDNSResolver struct {
	servers []string

	mu    sync.Mutex
	cache map[string]dnsCacheEntry
}

type dnsCacheEntry struct {
	ips     []string
	expires time.Time
}

func newDirectDNSResolver(servers []string) *directDNSResolver {
	if len(servers) == 0 {
		servers = defaultUpstreamDNSServers()
	}
	return &directDNSResolver{
		servers: servers,
		cache:   make(map[string]dnsCacheEntry),
	}
}

func defaultUpstreamDNSServers() []string {
	var out []string
	seen := map[string]bool{}
	add := func(addr string) {
		if !seen[addr] {
			seen[addr] = true
			out = append(out, addr)
		}
	}
	// Read system IPv4 nameservers from /etc/resolv.conf, skipping loopback.
	if f, err := os.Open("/etc/resolv.conf"); err == nil {
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if !strings.HasPrefix(line, "nameserver") {
				continue
			}
			fields := strings.Fields(line)
			if len(fields) < 2 {
				continue
			}
			ip := net.ParseIP(fields[1])
			if ip == nil || ip.To4() == nil || ip.IsLoopback() {
				continue
			}
			add(net.JoinHostPort(ip.String(), "53"))
		}
		_ = f.Close()
	}
	add("1.1.1.1:53")
	add("8.8.8.8:53")
	return out
}

// LookupIPv4 resolves host via upstream UDP DNS, filtering out any loopback IP.
func (d *directDNSResolver) LookupIPv4(ctx context.Context, host string) ([]string, error) {
	host = strings.TrimSuffix(strings.ToLower(strings.TrimSpace(host)), ".")
	if host == "" {
		return nil, errors.New("dns: empty host")
	}

	now := time.Now()
	d.mu.Lock()
	if entry, ok := d.cache[host]; ok && now.Before(entry.expires) && len(entry.ips) > 0 {
		ips := append([]string(nil), entry.ips...)
		d.mu.Unlock()
		return ips, nil
	}
	d.mu.Unlock()

	var lastErr error
	for _, srv := range d.servers {
		ips, err := queryDNSA(ctx, srv, host)
		if err != nil {
			lastErr = err
			continue
		}
		if len(ips) == 0 {
			lastErr = fmt.Errorf("dns: %s returned no non-loopback A records for %s", srv, host)
			continue
		}
		d.mu.Lock()
		d.cache[host] = dnsCacheEntry{ips: append([]string(nil), ips...), expires: time.Now().Add(dnsCacheTTL)}
		d.mu.Unlock()
		return ips, nil
	}
	if lastErr == nil {
		lastErr = fmt.Errorf("dns: failed to resolve %s", host)
	}
	return nil, lastErr
}

// queryDNSA sends a single RFC 1035 A-record UDP query to serverAddr and
// returns every non-loopback IPv4 address in the answer section.
func queryDNSA(ctx context.Context, serverAddr, host string) ([]string, error) {
	req, id, err := buildDNSAQuery(host)
	if err != nil {
		return nil, err
	}

	dialer := net.Dialer{Timeout: dnsQueryTimeout}
	conn, err := dialer.DialContext(ctx, "udp", serverAddr)
	if err != nil {
		return nil, err
	}
	defer conn.Close()

	deadline := time.Now().Add(dnsQueryTimeout)
	if dl, ok := ctx.Deadline(); ok && dl.Before(deadline) {
		deadline = dl
	}
	_ = conn.SetDeadline(deadline)

	if _, err := conn.Write(req); err != nil {
		return nil, err
	}
	buf := make([]byte, 1500)
	n, err := conn.Read(buf)
	if err != nil {
		return nil, err
	}
	return parseDNSAResponse(buf[:n], id)
}

func buildDNSAQuery(host string) ([]byte, uint16, error) {
	var idBytes [2]byte
	if _, err := rand.Read(idBytes[:]); err != nil {
		return nil, 0, err
	}
	id := binary.BigEndian.Uint16(idBytes[:])

	pkt := make([]byte, 12, 64)
	binary.BigEndian.PutUint16(pkt[0:2], id)
	binary.BigEndian.PutUint16(pkt[2:4], 0x0100) // standard query, RD=1
	binary.BigEndian.PutUint16(pkt[4:6], 1)      // QDCOUNT=1

	for _, label := range strings.Split(host, ".") {
		if len(label) == 0 || len(label) > 63 {
			return nil, 0, fmt.Errorf("dns: invalid label %q in %q", label, host)
		}
		pkt = append(pkt, byte(len(label)))
		pkt = append(pkt, label...)
	}
	pkt = append(pkt, 0x00) // root label
	pkt = append(pkt, 0x00, 0x01)
	pkt = append(pkt, 0x00, 0x01) // QTYPE=A, QCLASS=IN
	return pkt, id, nil
}

func parseDNSAResponse(pkt []byte, expectedID uint16) ([]string, error) {
	if len(pkt) < 12 {
		return nil, errors.New("dns: truncated header")
	}
	if binary.BigEndian.Uint16(pkt[0:2]) != expectedID {
		return nil, errors.New("dns: mismatched transaction id")
	}
	flags := binary.BigEndian.Uint16(pkt[2:4])
	if rcode := flags & 0x000f; rcode != 0 {
		return nil, fmt.Errorf("dns: rcode %d", rcode)
	}
	qdCount := int(binary.BigEndian.Uint16(pkt[4:6]))
	anCount := int(binary.BigEndian.Uint16(pkt[6:8]))

	off := 12
	for i := 0; i < qdCount; i++ {
		next, err := skipDNSName(pkt, off)
		if err != nil {
			return nil, err
		}
		if next+4 > len(pkt) {
			return nil, errors.New("dns: truncated question")
		}
		off = next + 4
	}

	var ips []string
	for i := 0; i < anCount; i++ {
		next, err := skipDNSName(pkt, off)
		if err != nil {
			return nil, err
		}
		if next+10 > len(pkt) {
			return nil, errors.New("dns: truncated answer header")
		}
		rtype := binary.BigEndian.Uint16(pkt[next : next+2])
		rclass := binary.BigEndian.Uint16(pkt[next+2 : next+4])
		rdlen := int(binary.BigEndian.Uint16(pkt[next+8 : next+10]))
		rdataStart := next + 10
		if rdataStart+rdlen > len(pkt) {
			return nil, errors.New("dns: truncated rdata")
		}
		if rtype == 1 && rclass == 1 && rdlen == 4 {
			ip := net.IPv4(pkt[rdataStart], pkt[rdataStart+1], pkt[rdataStart+2], pkt[rdataStart+3])
			if !ip.IsLoopback() && !ip.IsUnspecified() {
				ips = append(ips, ip.String())
			}
		}
		off = rdataStart + rdlen
	}
	return ips, nil
}

func skipDNSName(pkt []byte, off int) (int, error) {
	for steps := 0; steps < 128; steps++ {
		if off >= len(pkt) {
			return 0, errors.New("dns: name out of bounds")
		}
		l := int(pkt[off])
		if l == 0 {
			return off + 1, nil
		}
		if l&0xc0 == 0xc0 {
			if off+2 > len(pkt) {
				return 0, errors.New("dns: truncated compression pointer")
			}
			return off + 2, nil
		}
		if l&0xc0 != 0 {
			return 0, errors.New("dns: invalid label length")
		}
		off += 1 + l
	}
	return 0, errors.New("dns: name loop")
}

// upstreamProxy transparently forwards non-Skydive requests for chatgpt.com and
// ab.chatgpt.com to the real upstream servers via direct DNS (bypassing
// /etc/hosts), supporting HTTP/2, SSE streaming, and WebSocket upgrades.
type upstreamProxy struct {
	resolver *directDNSResolver
	h2Proxy  *httputil.ReverseProxy
	wsProxy  *httputil.ReverseProxy

	// testTarget, when non-nil (unit tests only), redirects upstream dialing
	// to a local httptest server instead of real chatgpt.com.
	testTarget *url.URL
}

func newUpstreamProxy(dnsServers []string, testTarget *url.URL) *upstreamProxy {
	p := &upstreamProxy{
		resolver:   newDirectDNSResolver(dnsServers),
		testTarget: testTarget,
	}

	dialCtx := func(ctx context.Context, network, addr string) (net.Conn, error) {
		if p.testTarget != nil {
			var d net.Dialer
			return d.DialContext(ctx, "tcp", p.testTarget.Host)
		}
		host, port, err := net.SplitHostPort(addr)
		if err != nil {
			host = addr
			port = "443"
		}
		ips, err := p.resolver.LookupIPv4(ctx, host)
		if err != nil {
			return nil, err
		}
		d := net.Dialer{Timeout: proxyDialTime, KeepAlive: 30 * time.Second}
		var lastErr error
		for _, ip := range ips {
			conn, derr := d.DialContext(ctx, "tcp", net.JoinHostPort(ip, port))
			if derr == nil {
				return conn, nil
			}
			lastErr = derr
		}
		return nil, lastErr
	}

	h2Tr := &http.Transport{
		DialContext:           dialCtx,
		ForceAttemptHTTP2:     true,
		DisableCompression:    true,
		MaxIdleConns:          64,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		TLSClientConfig:       &tls.Config{MinVersion: tls.VersionTLS12},
	}
	// Separate HTTP/1.1 transport for WebSocket Upgrade requests so Go's
	// ReverseProxy can cleanly perform 101 Switching Protocols hijacking.
	h1Tr := &http.Transport{
		DialContext:           dialCtx,
		ForceAttemptHTTP2:     false,
		DisableCompression:    true,
		TLSNextProto:          make(map[string]func(string, *tls.Conn) http.RoundTripper),
		MaxIdleConns:          32,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		TLSClientConfig:       &tls.Config{MinVersion: tls.VersionTLS12},
	}

	makeRP := func(tr http.RoundTripper) *httputil.ReverseProxy {
		return &httputil.ReverseProxy{
			Transport:     tr,
			FlushInterval: -1, // stream SSE tokens immediately without buffering
			Rewrite: func(pr *httputil.ProxyRequest) {
				if p.testTarget != nil {
					pr.SetURL(p.testTarget)
					pr.Out.Host = pr.In.Host
					return
				}
				host, _ := isAllowedUpstreamHost(pr.In.Host)
				pr.Out.URL.Scheme = "https"
				pr.Out.URL.Host = host
				pr.Out.Host = host
				// Never add X-Forwarded-For: 127.0.0.1 toward Cloudflare.
			},
			ModifyResponse: func(resp *http.Response) error {
				// Prevent Chrome from trying HTTP/3 QUIC on UDP/443 against 127.0.0.1.
				resp.Header.Del("Alt-Svc")
				return nil
			},
			ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
				if errors.Is(err, context.Canceled) {
					return
				}
				log.Printf("server: upstream proxy %s %s%s: %v", r.Method, r.Host, r.URL.Path, err)
				writeJSONError(w, http.StatusBadGateway, "upstream_proxy_failed")
			},
		}
	}

	p.h2Proxy = makeRP(h2Tr)
	p.wsProxy = makeRP(h1Tr)
	return p
}

// ServeHTTP proxies an allowed chatgpt.com / ab.chatgpt.com request upstream.
// Returns false if the Host is not on the allowlist.
func (p *upstreamProxy) ServeHTTP(w http.ResponseWriter, r *http.Request) bool {
	if _, ok := isAllowedUpstreamHost(r.Host); !ok {
		return false
	}
	if strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
		p.wsProxy.ServeHTTP(w, r)
		return true
	}
	p.h2Proxy.ServeHTTP(w, r)
	return true
}
