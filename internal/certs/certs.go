// Package certs generates and maintains the local Root CA and SAN leaf
// certificate used by the Skydive local emulator's HTTPS listener.
//
// The certificates are intentionally short-lived for the leaf (365 days) so
// that Apple platforms accept them: macOS rejects leaf certificates whose
// validity period exceeds 825 days. The Root CA is valid for 10 years and is
// meant to be trusted explicitly via `security add-trusted-cert`.
package certs

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"fmt"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	caCertFile   = "ca.crt"
	caKeyFile    = "ca.key"
	leafCertFile = "leaf.crt"
	leafKeyFile  = "leaf.key"

	caValidityDays   = 3650 // 10 years
	leafValidityDays = 365  // must stay well below Apple's 825-day limit

	// Regenerate when the remaining lifetime drops below these margins so we
	// never serve a certificate that is about to expire.
	leafRenewBefore = 24 * time.Hour
	caRenewBefore   = 30 * 24 * time.Hour

	caCommonName   = "Skydive Redirect Root CA"
	leafCommonName = "Skydive Redirect"
)

// defaultDNSNames are the hosts Skydive.app contacts for its companion API.
var defaultDNSNames = []string{
	"chatgpt.com",
	"ab.chatgpt.com",
	"featureassets.org",
	"localhost",
}

// defaultIPs are the loopback addresses the emulator listens on.
var defaultIPs = []net.IP{
	net.ParseIP("127.0.0.1"),
	net.ParseIP("::1"),
}

// Bundle describes the on-disk certificate material and a ready-to-use TLS
// server configuration built from it.
type Bundle struct {
	Dir        string
	CACertPath string
	CAKeyPath  string
	CertPath   string
	KeyPath    string
	TLSConfig  *tls.Config
}

// Ensure generates (or loads existing valid) local Root CA + SAN leaf cert
// covering dnsNames (default: chatgpt.com, ab.chatgpt.com, featureassets.org,
// localhost) and IPs 127.0.0.1, ::1 inside dir.
//
// Existing files are reused only when the leaf chains to the CA, is not
// expired, its private key matches, and it covers every requested DNS name and
// IP address. Otherwise all four files are regenerated from scratch.
func Ensure(dir string, extraDNS []string) (*Bundle, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, errors.New("certs: directory must not be empty")
	}
	absDir, err := filepath.Abs(dir)
	if err != nil {
		return nil, fmt.Errorf("certs: resolve directory %q: %w", dir, err)
	}
	if err := os.MkdirAll(absDir, 0o700); err != nil {
		return nil, fmt.Errorf("certs: create directory %q: %w", absDir, err)
	}

	names, ips := requestedSANs(extraDNS)

	b := &Bundle{
		Dir:        absDir,
		CACertPath: filepath.Join(absDir, caCertFile),
		CAKeyPath:  filepath.Join(absDir, caKeyFile),
		CertPath:   filepath.Join(absDir, leafCertFile),
		KeyPath:    filepath.Join(absDir, leafKeyFile),
	}

	if err := validateExisting(b, names, ips, time.Now()); err == nil {
		if err := b.loadTLS(); err == nil {
			return b, nil
		}
	}

	if err := generate(b, names, ips); err != nil {
		return nil, err
	}
	if err := b.loadTLS(); err != nil {
		return nil, err
	}
	return b, nil
}

// loadTLS builds the server TLS configuration from the leaf key pair.
func (b *Bundle) loadTLS() error {
	pair, err := tls.LoadX509KeyPair(b.CertPath, b.KeyPath)
	if err != nil {
		return fmt.Errorf("certs: load leaf key pair: %w", err)
	}
	if len(pair.Certificate) == 0 {
		return errors.New("certs: leaf certificate chain is empty")
	}
	leaf, err := x509.ParseCertificate(pair.Certificate[0])
	if err != nil {
		return fmt.Errorf("certs: parse leaf certificate: %w", err)
	}
	pair.Leaf = leaf

	b.TLSConfig = &tls.Config{
		Certificates: []tls.Certificate{pair},
		MinVersion:   tls.VersionTLS12,
		NextProtos:   []string{"h2", "http/1.1"},
	}
	return nil
}

// requestedSANs merges the default SANs with caller-supplied extras. Extras
// that parse as IP addresses are routed to the IP SAN list; everything else is
// treated as a DNS name. Results are lower-cased, de-duplicated and ordered.
func requestedSANs(extra []string) ([]string, []net.IP) {
	var names []string
	seen := make(map[string]struct{}, len(defaultDNSNames)+len(extra))
	addName := func(raw string) {
		name := strings.ToLower(strings.TrimSuffix(strings.TrimSpace(raw), "."))
		if name == "" {
			return
		}
		if _, dup := seen[name]; dup {
			return
		}
		seen[name] = struct{}{}
		names = append(names, name)
	}
	for _, name := range defaultDNSNames {
		addName(name)
	}

	ips := make([]net.IP, 0, len(defaultIPs)+len(extra))
	ips = append(ips, defaultIPs...)
	for _, raw := range extra {
		if ip := net.ParseIP(strings.TrimSpace(raw)); ip != nil {
			ips = append(ips, ip)
			continue
		}
		addName(raw)
	}
	return names, ips
}

// validateExisting checks whether on-disk material can be reused as-is.
func validateExisting(b *Bundle, wantDNS []string, wantIPs []net.IP, now time.Time) error {
	caCert, err := loadCertificate(b.CACertPath)
	if err != nil {
		return err
	}
	caKey, err := loadECDSAPrivateKey(b.CAKeyPath)
	if err != nil {
		return err
	}
	if !publicKeysEqual(caCert.PublicKey, &caKey.PublicKey) {
		return errors.New("certs: CA private key does not match CA certificate")
	}
	if !caCert.IsCA || caCert.KeyUsage&x509.KeyUsageCertSign == 0 {
		return errors.New("certs: CA certificate lacks CA capabilities")
	}
	if err := caCert.CheckSignatureFrom(caCert); err != nil {
		return fmt.Errorf("certs: CA certificate is not self-signed: %w", err)
	}

	leafCert, err := loadCertificate(b.CertPath)
	if err != nil {
		return err
	}
	leafKey, err := loadECDSAPrivateKey(b.KeyPath)
	if err != nil {
		return err
	}
	if !publicKeysEqual(leafCert.PublicKey, &leafKey.PublicKey) {
		return errors.New("certs: leaf private key does not match leaf certificate")
	}
	if leafCert.IsCA {
		return errors.New("certs: leaf certificate must not be a CA")
	}

	// Chain verification also enforces the validity window.
	roots := x509.NewCertPool()
	roots.AddCert(caCert)
	if _, err := leafCert.Verify(x509.VerifyOptions{
		Roots:       roots,
		CurrentTime: now,
		KeyUsages:   []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
	}); err != nil {
		return fmt.Errorf("certs: leaf certificate does not verify against CA: %w", err)
	}
	if now.Add(leafRenewBefore).After(leafCert.NotAfter) {
		return errors.New("certs: leaf certificate is expired or about to expire")
	}
	if now.Add(caRenewBefore).After(caCert.NotAfter) {
		return errors.New("certs: CA certificate is expired or about to expire")
	}

	for _, name := range wantDNS {
		if err := leafCert.VerifyHostname(name); err != nil {
			return fmt.Errorf("certs: leaf certificate does not cover %q: %w", name, err)
		}
	}
	for _, ip := range wantIPs {
		if err := leafCert.VerifyHostname(ip.String()); err != nil {
			return fmt.Errorf("certs: leaf certificate does not cover IP %s: %w", ip, err)
		}
	}
	return nil
}

// generate creates a fresh CA + leaf pair and writes it atomically to disk.
func generate(b *Bundle, dnsNames []string, ips []net.IP) error {
	caKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return fmt.Errorf("certs: generate CA key: %w", err)
	}
	leafKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return fmt.Errorf("certs: generate leaf key: %w", err)
	}

	now := time.Now()
	notBefore := now.Add(-5 * time.Minute)
	caSerial, err := randomSerial()
	if err != nil {
		return err
	}
	leafSerial, err := randomSerial()
	if err != nil {
		return err
	}

	caTemplate := &x509.Certificate{
		SerialNumber:          caSerial,
		Subject:               pkix.Name{CommonName: caCommonName, Organization: []string{"Skydive Redirect"}},
		NotBefore:             notBefore,
		NotAfter:              notBefore.AddDate(0, 0, caValidityDays),
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign | x509.KeyUsageDigitalSignature,
		BasicConstraintsValid: true,
		IsCA:                  true,
		MaxPathLen:            1,
	}

	caDER, err := x509.CreateCertificate(rand.Reader, caTemplate, caTemplate, &caKey.PublicKey, caKey)
	if err != nil {
		return fmt.Errorf("certs: create CA certificate: %w", err)
	}
	caCert, err := x509.ParseCertificate(caDER)
	if err != nil {
		return fmt.Errorf("certs: parse created CA certificate: %w", err)
	}

	leafTemplate := &x509.Certificate{
		SerialNumber: leafSerial,
		Subject: pkix.Name{
			CommonName:   leafCommonName,
			Organization: []string{"Skydive Redirect"},
		},
		NotBefore:             notBefore,
		NotAfter:              notBefore.AddDate(0, 0, leafValidityDays),
		KeyUsage:              x509.KeyUsageDigitalSignature,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		BasicConstraintsValid: true,
		IsCA:                  false,
		DNSNames:              append([]string(nil), dnsNames...),
		IPAddresses:           append([]net.IP(nil), ips...),
	}
	// Guard the Apple 825-day rule explicitly, even if the constant changes.
	if max := now.AddDate(0, 0, 825); leafTemplate.NotAfter.After(max) {
		return errors.New("certs: leaf validity exceeds Apple's 825-day limit")
	}

	leafDER, err := x509.CreateCertificate(rand.Reader, leafTemplate, caCert, &leafKey.PublicKey, caKey)
	if err != nil {
		return fmt.Errorf("certs: create leaf certificate: %w", err)
	}

	caKeyDER, err := x509.MarshalECPrivateKey(caKey)
	if err != nil {
		return fmt.Errorf("certs: marshal CA key: %w", err)
	}
	leafKeyDER, err := x509.MarshalECPrivateKey(leafKey)
	if err != nil {
		return fmt.Errorf("certs: marshal leaf key: %w", err)
	}

	writes := []struct {
		path string
		data []byte
		mode os.FileMode
	}{
		{b.CACertPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: caDER}), 0o644},
		{b.CAKeyPath, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: caKeyDER}), 0o600},
		{b.CertPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: leafDER}), 0o644},
		{b.KeyPath, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: leafKeyDER}), 0o600},
	}
	// Write private keys first so a partial failure never leaves a CA
	// certificate without its key on disk.
	for _, w := range writes {
		if err := writeFileAtomic(w.path, w.data, w.mode); err != nil {
			return err
		}
	}
	return nil
}

func randomSerial() (*big.Int, error) {
	limit := new(big.Int).Lsh(big.NewInt(1), 128)
	serial, err := rand.Int(rand.Reader, limit)
	if err != nil {
		return nil, fmt.Errorf("certs: generate serial number: %w", err)
	}
	// Serial numbers must be positive.
	return serial.Add(serial, big.NewInt(1)), nil
}

func loadCertificate(path string) (*x509.Certificate, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	block, _ := pem.Decode(data)
	if block == nil || block.Type != "CERTIFICATE" {
		return nil, fmt.Errorf("certs: %s does not contain a PEM certificate", path)
	}
	cert, err := x509.ParseCertificate(block.Bytes)
	if err != nil {
		return nil, fmt.Errorf("certs: parse %s: %w", path, err)
	}
	return cert, nil
}

func loadECDSAPrivateKey(path string) (*ecdsa.PrivateKey, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	block, _ := pem.Decode(data)
	if block == nil {
		return nil, fmt.Errorf("certs: %s does not contain a PEM block", path)
	}
	if key, err := x509.ParseECPrivateKey(block.Bytes); err == nil {
		return key, nil
	}
	parsed, err := x509.ParsePKCS8PrivateKey(block.Bytes)
	if err != nil {
		return nil, fmt.Errorf("certs: parse %s: %w", path, err)
	}
	key, ok := parsed.(*ecdsa.PrivateKey)
	if !ok {
		return nil, fmt.Errorf("certs: %s is not an ECDSA private key", path)
	}
	return key, nil
}

// publicKeysEqual compares two public keys by their PKIX encoding, which works
// for the ECDSA keys we generate as well as any compatible key type.
func publicKeysEqual(a, b any) bool {
	ader, err := x509.MarshalPKIXPublicKey(a)
	if err != nil {
		return false
	}
	bder, err := x509.MarshalPKIXPublicKey(b)
	if err != nil {
		return false
	}
	return bytes.Equal(ader, bder)
}

func writeFileAtomic(path string, data []byte, mode os.FileMode) error {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".tmp-"+filepath.Base(path)+"-*")
	if err != nil {
		return fmt.Errorf("certs: create temp file for %s: %w", path, err)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)

	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return fmt.Errorf("certs: write %s: %w", path, err)
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return fmt.Errorf("certs: sync %s: %w", path, err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("certs: close %s: %w", path, err)
	}
	if err := os.Chmod(tmpName, mode); err != nil {
		return fmt.Errorf("certs: chmod %s: %w", path, err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("certs: install %s: %w", path, err)
	}
	return nil
}
