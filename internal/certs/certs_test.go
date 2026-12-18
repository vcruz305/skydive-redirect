package certs

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func mustEnsure(t *testing.T, dir string, extra []string) *Bundle {
	t.Helper()
	b, err := Ensure(dir, extra)
	if err != nil {
		t.Fatalf("Ensure(%q, %v) error: %v", dir, extra, err)
	}
	return b
}

func mustReadCert(t *testing.T, path string) *x509.Certificate {
	t.Helper()
	cert, err := loadCertificate(path)
	if err != nil {
		t.Fatalf("load certificate %s: %v", path, err)
	}
	return cert
}

func mustReadFile(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return data
}

// handshake performs a TLS handshake against cfg over an in-memory pipe and
// returns the certificate presented by the server.
func handshake(t *testing.T, cfg *tls.Config, roots *x509.CertPool, serverName string) *x509.Certificate {
	t.Helper()
	serverConn, clientConn := net.Pipe()
	deadline := time.Now().Add(10 * time.Second)
	if err := serverConn.SetDeadline(deadline); err != nil {
		t.Fatalf("set server deadline: %v", err)
	}
	if err := clientConn.SetDeadline(deadline); err != nil {
		t.Fatalf("set client deadline: %v", err)
	}
	defer serverConn.Close()
	defer clientConn.Close()

	serverErr := make(chan error, 1)
	go func() {
		server := tls.Server(serverConn, cfg)
		serverErr <- server.Handshake()
	}()

	client := tls.Client(clientConn, &tls.Config{
		RootCAs:    roots,
		ServerName: serverName,
		MinVersion: tls.VersionTLS12,
	})
	if err := client.Handshake(); err != nil {
		t.Fatalf("client handshake with ServerName %q failed: %v", serverName, err)
	}
	if err := <-serverErr; err != nil {
		t.Fatalf("server handshake failed: %v", err)
	}
	peers := client.ConnectionState().PeerCertificates
	if len(peers) == 0 {
		t.Fatal("client received no peer certificate")
	}
	return peers[0]
}

func TestEnsureCreatesValidBundle(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "nested", "certs")
	b := mustEnsure(t, dir, nil)

	if b.Dir != dir {
		t.Fatalf("Bundle.Dir = %q, want %q", b.Dir, dir)
	}
	for _, p := range []string{b.CACertPath, b.CAKeyPath, b.CertPath, b.KeyPath} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("expected file %s: %v", p, err)
		}
	}
	if b.TLSConfig == nil || len(b.TLSConfig.Certificates) != 1 {
		t.Fatal("TLSConfig not populated with a server certificate")
	}
	if b.TLSConfig.MinVersion < tls.VersionTLS12 {
		t.Fatalf("TLSConfig.MinVersion = %#x, want >= TLS 1.2", b.TLSConfig.MinVersion)
	}

	for _, path := range []string{b.CAKeyPath, b.KeyPath} {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatalf("stat %s: %v", path, err)
		}
		if perm := info.Mode().Perm(); perm != 0o600 {
			t.Fatalf("%s permissions = %#o, want 0600", path, perm)
		}
	}

	ca := mustReadCert(t, b.CACertPath)
	if !ca.IsCA || !ca.BasicConstraintsValid {
		t.Fatal("CA certificate is not marked as a CA")
	}
	if ca.KeyUsage&x509.KeyUsageCertSign == 0 {
		t.Fatal("CA certificate lacks KeyUsageCertSign")
	}
	if err := ca.CheckSignatureFrom(ca); err != nil {
		t.Fatalf("CA certificate is not self-signed: %v", err)
	}
	if _, ok := ca.PublicKey.(*ecdsa.PublicKey); !ok {
		t.Fatalf("CA public key is %T, want ECDSA", ca.PublicKey)
	}
	if curve := ca.PublicKey.(*ecdsa.PublicKey).Curve; curve != elliptic.P256() {
		t.Fatalf("CA curve = %v, want P-256", curve)
	}
	caLifetime := ca.NotAfter.Sub(ca.NotBefore)
	if caLifetime < 9*365*24*time.Hour {
		t.Fatalf("CA lifetime = %v, want ~10 years", caLifetime)
	}

	leaf := mustReadCert(t, b.CertPath)
	if leaf.IsCA {
		t.Fatal("leaf certificate must not be a CA")
	}
	if !leaf.BasicConstraintsValid {
		t.Fatal("leaf certificate BasicConstraintsValid = false")
	}
	if leaf.KeyUsage != x509.KeyUsageDigitalSignature {
		t.Fatalf("leaf KeyUsage = %v, want DigitalSignature", leaf.KeyUsage)
	}
	if len(leaf.ExtKeyUsage) != 1 || leaf.ExtKeyUsage[0] != x509.ExtKeyUsageServerAuth {
		t.Fatalf("leaf ExtKeyUsage = %v, want [ServerAuth]", leaf.ExtKeyUsage)
	}
	if _, ok := leaf.PublicKey.(*ecdsa.PublicKey); !ok {
		t.Fatalf("leaf public key is %T, want ECDSA", leaf.PublicKey)
	}
	if curve := leaf.PublicKey.(*ecdsa.PublicKey).Curve; curve != elliptic.P256() {
		t.Fatalf("leaf curve = %v, want P-256", curve)
	}

	now := time.Now()
	leafLifetime := leaf.NotAfter.Sub(leaf.NotBefore)
	if leafLifetime > 365*24*time.Hour {
		t.Fatalf("leaf lifetime = %v, want <= 365 days", leafLifetime)
	}
	if leaf.NotAfter.Before(now) {
		t.Fatalf("leaf certificate expired at %v", leaf.NotAfter)
	}
	if leaf.NotBefore.After(now.Add(time.Minute)) {
		t.Fatalf("leaf NotBefore %v is in the future", leaf.NotBefore)
	}

	for _, want := range defaultDNSNames {
		if err := leaf.VerifyHostname(want); err != nil {
			t.Fatalf("leaf does not cover %q: %v", want, err)
		}
	}
	for _, want := range []string{"127.0.0.1", "::1"} {
		if err := leaf.VerifyHostname(want); err != nil {
			t.Fatalf("leaf does not cover IP %q: %v", want, err)
		}
	}

	roots := x509.NewCertPool()
	roots.AddCert(ca)
	if _, err := leaf.Verify(x509.VerifyOptions{
		Roots:     roots,
		DNSName:   "chatgpt.com",
		KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
	}); err != nil {
		t.Fatalf("leaf does not verify against CA: %v", err)
	}

	for _, name := range []string{"chatgpt.com", "ab.chatgpt.com"} {
		peer := handshake(t, b.TLSConfig, roots, name)
		if err := peer.VerifyHostname(name); err != nil {
			t.Fatalf("presented certificate does not cover %q: %v", name, err)
		}
	}
}

func TestEnsureReusesValidBundle(t *testing.T) {
	dir := t.TempDir()
	first := mustEnsure(t, dir, nil)

	snapshot := map[string][]byte{
		first.CACertPath: mustReadFile(t, first.CACertPath),
		first.CAKeyPath:  mustReadFile(t, first.CAKeyPath),
		first.CertPath:   mustReadFile(t, first.CertPath),
		first.KeyPath:    mustReadFile(t, first.KeyPath),
	}
	before, err := os.Stat(first.CertPath)
	if err != nil {
		t.Fatal(err)
	}
	leafBefore := mustReadCert(t, first.CertPath)

	second := mustEnsure(t, dir, nil)
	leafAfter := mustReadCert(t, second.CertPath)
	if leafAfter.SerialNumber.Cmp(leafBefore.SerialNumber) != 0 {
		t.Fatal("Ensure regenerated the leaf despite valid existing material")
	}
	for path, want := range snapshot {
		got := mustReadFile(t, path)
		if string(got) != string(want) {
			t.Fatalf("%s changed on reuse", path)
		}
	}
	after, err := os.Stat(second.CertPath)
	if err != nil {
		t.Fatal(err)
	}
	if !after.ModTime().Equal(before.ModTime()) {
		t.Fatalf("leaf file was rewritten on reuse (mtime %v -> %v)", before.ModTime(), after.ModTime())
	}
}

func TestEnsureRegeneratesWhenCoverageMissing(t *testing.T) {
	dir := t.TempDir()
	first := mustEnsure(t, dir, nil)
	firstLeaf := mustReadCert(t, first.CertPath)

	second := mustEnsure(t, dir, []string{"Extra.Example."})
	secondLeaf := mustReadCert(t, second.CertPath)
	if secondLeaf.SerialNumber.Cmp(firstLeaf.SerialNumber) == 0 {
		t.Fatal("leaf was reused even though a new DNS name was requested")
	}
	if err := secondLeaf.VerifyHostname("extra.example"); err != nil {
		t.Fatalf("regenerated leaf does not cover extra.example: %v", err)
	}

	// A subset of names must still reuse the broader certificate.
	third := mustEnsure(t, dir, []string{"extra.example"})
	thirdLeaf := mustReadCert(t, third.CertPath)
	if thirdLeaf.SerialNumber.Cmp(secondLeaf.SerialNumber) != 0 {
		t.Fatal("leaf was regenerated for an already-covered name set")
	}
	// Defaults are always included.
	for _, want := range defaultDNSNames {
		if err := thirdLeaf.VerifyHostname(want); err != nil {
			t.Fatalf("leaf lost default name %q: %v", want, err)
		}
	}
}

func TestEnsureExtraSANNormalization(t *testing.T) {
	b := mustEnsure(t, t.TempDir(), []string{"  CHATGPT.com  ", "", "graph.example.", "127.0.0.2"})
	leaf := mustReadCert(t, b.CertPath)

	count := 0
	for _, name := range leaf.DNSNames {
		if name == "chatgpt.com" {
			count++
		}
	}
	if count != 1 {
		t.Fatalf("chatgpt.com appears %d times in DNSNames %v, want 1", count, leaf.DNSNames)
	}
	if err := leaf.VerifyHostname("graph.example"); err != nil {
		t.Fatalf("leaf does not cover graph.example: %v", err)
	}
	if err := leaf.VerifyHostname("127.0.0.2"); err != nil {
		t.Fatalf("IP extras are not routed into IPAddresses: %v", err)
	}
	for _, ip := range leaf.IPAddresses {
		if ip.Equal(net.ParseIP("127.0.0.1")) || ip.Equal(net.ParseIP("::1")) {
			return
		}
	}
	t.Fatalf("default loopback IPs missing from %v", leaf.IPAddresses)
}

func TestEnsureRegeneratesInvalidMaterial(t *testing.T) {
	t.Run("corrupt leaf certificate", func(t *testing.T) {
		dir := t.TempDir()
		first := mustEnsure(t, dir, nil)
		leafBefore := mustReadCert(t, first.CertPath)
		if err := os.WriteFile(first.CertPath, []byte("not a certificate"), 0o644); err != nil {
			t.Fatal(err)
		}
		second := mustEnsure(t, dir, nil)
		leafAfter := mustReadCert(t, second.CertPath)
		if leafAfter.SerialNumber.Cmp(leafBefore.SerialNumber) == 0 {
			t.Fatal("corrupt leaf certificate was not regenerated")
		}
		if err := leafAfter.VerifyHostname("chatgpt.com"); err != nil {
			t.Fatalf("regenerated leaf is invalid: %v", err)
		}
	})

	t.Run("missing leaf private key", func(t *testing.T) {
		dir := t.TempDir()
		b := mustEnsure(t, dir, nil)
		leafBefore := mustReadCert(t, b.CertPath)
		if err := os.Remove(b.KeyPath); err != nil {
			t.Fatal(err)
		}
		regenerated := mustEnsure(t, dir, nil)
		if _, err := os.Stat(regenerated.KeyPath); err != nil {
			t.Fatalf("leaf key was not regenerated: %v", err)
		}
		leafAfter := mustReadCert(t, regenerated.CertPath)
		if leafAfter.SerialNumber.Cmp(leafBefore.SerialNumber) == 0 {
			t.Fatal("leaf was reused after its key was deleted")
		}
	})

	t.Run("leaf signed by different CA", func(t *testing.T) {
		dirA := t.TempDir()
		dirB := t.TempDir()
		a := mustEnsure(t, dirA, nil)
		b := mustEnsure(t, dirB, nil)
		leafB := mustReadCert(t, b.CertPath)
		if err := os.WriteFile(b.CertPath, mustReadFile(t, a.CertPath), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(b.KeyPath, mustReadFile(t, a.KeyPath), 0o600); err != nil {
			t.Fatal(err)
		}
		regenerated := mustEnsure(t, dirB, nil)
		leafAfter := mustReadCert(t, regenerated.CertPath)
		if leafAfter.SerialNumber.Cmp(leafB.SerialNumber) == 0 {
			t.Fatal("foreign leaf was reused")
		}
		roots := x509.NewCertPool()
		roots.AddCert(mustReadCert(t, regenerated.CACertPath))
		if _, err := leafAfter.Verify(x509.VerifyOptions{
			Roots:     roots,
			DNSName:   "chatgpt.com",
			KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		}); err != nil {
			t.Fatalf("regenerated leaf does not chain to local CA: %v", err)
		}
	})

	t.Run("expired leaf", func(t *testing.T) {
		dir := t.TempDir()
		b := mustEnsure(t, dir, nil)
		ca := mustReadCert(t, b.CACertPath)
		caKey, err := loadECDSAPrivateKey(b.CAKeyPath)
		if err != nil {
			t.Fatal(err)
		}
		leafKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
		if err != nil {
			t.Fatal(err)
		}
		tmpl := &x509.Certificate{
			SerialNumber:          ca.SerialNumber,
			Subject:               pkix.Name{CommonName: "expired leaf"},
			NotBefore:             time.Now().Add(-48 * time.Hour),
			NotAfter:              time.Now().Add(-24 * time.Hour),
			KeyUsage:              x509.KeyUsageDigitalSignature,
			ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
			BasicConstraintsValid: true,
			DNSNames:              append([]string(nil), defaultDNSNames...),
			IPAddresses:           append([]net.IP(nil), defaultIPs...),
		}
		der, err := x509.CreateCertificate(rand.Reader, tmpl, ca, &leafKey.PublicKey, caKey)
		if err != nil {
			t.Fatal(err)
		}
		keyDER, err := x509.MarshalECPrivateKey(leafKey)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(b.CertPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(b.KeyPath, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}), 0o600); err != nil {
			t.Fatal(err)
		}
		regenerated := mustEnsure(t, dir, nil)
		leafAfter := mustReadCert(t, regenerated.CertPath)
		if !leafAfter.NotAfter.After(time.Now()) {
			t.Fatal("expired leaf was reused")
		}
		if err := leafAfter.VerifyHostname("chatgpt.com"); err != nil {
			t.Fatalf("regenerated leaf is invalid: %v", err)
		}
	})
}

func TestTLSConfigRejectsOtherServerNames(t *testing.T) {
	b := mustEnsure(t, t.TempDir(), nil)
	roots := x509.NewCertPool()
	roots.AddCert(mustReadCert(t, b.CACertPath))

	serverConn, clientConn := net.Pipe()
	deadline := time.Now().Add(10 * time.Second)
	_ = serverConn.SetDeadline(deadline)
	_ = clientConn.SetDeadline(deadline)
	defer serverConn.Close()
	defer clientConn.Close()

	go func() {
		server := tls.Server(serverConn, b.TLSConfig)
		_ = server.Handshake()
	}()

	client := tls.Client(clientConn, &tls.Config{
		RootCAs:    roots,
		ServerName: "example.com",
		MinVersion: tls.VersionTLS12,
	})
	if err := client.Handshake(); err == nil {
		t.Fatal("handshake succeeded for an unrelated ServerName")
	}
}

func TestEnsureEmptyDir(t *testing.T) {
	if _, err := Ensure("", nil); err == nil {
		t.Fatal("Ensure(\"\") succeeded, want error")
	}
}
