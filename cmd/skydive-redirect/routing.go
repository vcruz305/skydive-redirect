package main

import (
	"bytes"
	"crypto/x509"
	"encoding/pem"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"os/user"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/vcruz305/skydive-redirect/internal/certs"
)

const (
	hostsFilePath   = "/etc/hosts"
	systemKeychain  = "/Library/Keychains/System.keychain"
	beginMarker     = "# BEGIN SKYDIVE-REDIRECT"
	endMarker       = "# END SKYDIVE-REDIRECT"
	legacyBeginMark = "# BEGIN SKYDIVE-LOCAL-EMULATOR"
	legacyEndMark   = "# END SKYDIVE-LOCAL-EMULATOR"
	expectedCACN    = "Skydive Redirect Root CA"
)

func runEnable(args []string) error {
	fs := flag.NewFlagSet("skydive-redirect enable", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	certDir := fs.String("cert-dir", defaultCertDir, "directory holding the local Root CA + leaf cert (~ expanded)")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if runtime.GOOS != "darwin" {
		return errors.New("enable is only supported on macOS")
	}
	if os.Geteuid() != 0 {
		return errors.New("enable must be run as root (try: sudo skydive-redirect enable)")
	}

	resolvedDir, err := expandUserHome(*certDir)
	if err != nil {
		return err
	}
	bundle, err := certs.Ensure(resolvedDir, nil)
	if err != nil {
		return fmt.Errorf("ensure local CA: %w", err)
	}
	chownDirForSudoUser(resolvedDir)

	if err := validateCACertFile(bundle.CACertPath); err != nil {
		return fmt.Errorf("refusing to trust CA: %w", err)
	}
	fmt.Printf("CA certificate OK: %s\n", bundle.CACertPath)

	// Install CA trust BEFORE touching /etc/hosts so a failure never leaves half-configured routing.
	_ = exec.Command("security", "remove-trusted-cert", "-d", bundle.CACertPath).Run()
	if out, err := exec.Command("security", "add-trusted-cert", "-d", "-r", "trustRoot", "-k", systemKeychain, bundle.CACertPath).CombinedOutput(); err != nil {
		return fmt.Errorf("trust CA in %s: %v (%s)", systemKeychain, err, strings.TrimSpace(string(out)))
	}
	fmt.Printf("Trusted CA in %s\n", systemKeychain)

	if err := updateHostsFile(true); err != nil {
		return err
	}
	flushMacOSDNS()
	fmt.Println("Local routing enabled. Start the bridge with:")
	fmt.Println("  sudo skydive-redirect run --openai-base-url http://127.0.0.1:8890/v1")
	return nil
}

func runDisable(args []string) error {
	fs := flag.NewFlagSet("skydive-redirect disable", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	certDir := fs.String("cert-dir", defaultCertDir, "directory holding the local Root CA (~ expanded)")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if runtime.GOOS != "darwin" {
		return errors.New("disable is only supported on macOS")
	}
	if os.Geteuid() != 0 {
		return errors.New("disable must be run as root (try: sudo skydive-redirect disable)")
	}

	if err := updateHostsFile(false); err != nil {
		return err
	}

	resolvedDir, err := expandUserHome(*certDir)
	if err == nil {
		caPath := filepath.Join(resolvedDir, "ca.crt")
		if _, statErr := os.Stat(caPath); statErr == nil {
			if err := exec.Command("security", "remove-trusted-cert", "-d", caPath).Run(); err == nil {
				fmt.Printf("Removed CA trust: %s\n", caPath)
			}
		}
	}
	// Also clean up legacy prototype CA trust if present.
	if home := realUserHome(); home != "" {
		legacyCA := filepath.Join(home, ".skydive-local-emulator", "certs", "ca.crt")
		if _, statErr := os.Stat(legacyCA); statErr == nil {
			_ = exec.Command("security", "remove-trusted-cert", "-d", legacyCA).Run()
		}
	}

	flushMacOSDNS()
	fmt.Println("Local routing disabled. Stock chatgpt.com networking restored.")
	return nil
}

func validateCACertFile(path string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	blk, _ := pem.Decode(raw)
	if blk == nil {
		return fmt.Errorf("%s is not valid PEM", path)
	}
	cert, err := x509.ParseCertificate(blk.Bytes)
	if err != nil {
		return err
	}
	if !cert.IsCA {
		return fmt.Errorf("%s is not a CA certificate (CA:TRUE missing)", path)
	}
	if cert.Subject.CommonName != expectedCACN {
		return fmt.Errorf("%s CN=%q, want %q", path, cert.Subject.CommonName, expectedCACN)
	}
	return nil
}

func updateHostsFile(enable bool) error {
	orig, err := os.ReadFile(hostsFilePath)
	if err != nil {
		return fmt.Errorf("read %s: %w", hostsFilePath, err)
	}

	cleaned, err := stripManagedHostsBlocks(string(orig))
	if err != nil {
		return err
	}

	var next strings.Builder
	next.WriteString(cleaned)
	if enable {
		if len(cleaned) > 0 && !strings.HasSuffix(cleaned, "\n") {
			next.WriteByte('\n')
		}
		next.WriteString(beginMarker + "\n")
		next.WriteString("127.0.0.1 chatgpt.com ab.chatgpt.com\n")
		next.WriteString("::1 chatgpt.com ab.chatgpt.com\n")
		next.WriteString(endMarker + "\n")
	}

	nextBytes := []byte(next.String())
	if bytes.Equal(orig, nextBytes) {
		if enable {
			fmt.Printf("%s already up to date\n", hostsFilePath)
		} else {
			fmt.Printf("No skydive-redirect block in %s\n", hostsFilePath)
		}
		return nil
	}

	if enable {
		backup := fmt.Sprintf("%s.skydive-redirect.bak.%s", hostsFilePath, time.Now().Format("20060102-150405"))
		if err := os.WriteFile(backup, orig, 0o644); err != nil {
			return fmt.Errorf("backup %s: %w", hostsFilePath, err)
		}
		fmt.Printf("Backed up %s -> %s\n", hostsFilePath, backup)
	}

	tmp, err := os.CreateTemp(filepath.Dir(hostsFilePath), ".hosts.skydive-redirect.*")
	if err != nil {
		return fmt.Errorf("create temp hosts file: %w", err)
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)

	if _, err := tmp.Write(nextBytes); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(0o644); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, hostsFilePath); err != nil {
		return fmt.Errorf("replace %s: %w", hostsFilePath, err)
	}
	if enable {
		fmt.Printf("Updated %s with %s block\n", hostsFilePath, beginMarker)
	} else {
		fmt.Printf("Removed managed block from %s\n", hostsFilePath)
	}
	return nil
}

func stripManagedHostsBlocks(content string) (string, error) {
	lines := strings.Split(content, "\n")
	var out []string
	inBlock := ""
	for _, line := range lines {
		switch {
		case line == beginMarker:
			if inBlock != "" {
				return "", fmt.Errorf("nested managed marker in %s", hostsFilePath)
			}
			inBlock = endMarker
			continue
		case line == legacyBeginMark:
			if inBlock != "" {
				return "", fmt.Errorf("nested managed marker in %s", hostsFilePath)
			}
			inBlock = legacyEndMark
			continue
		case inBlock != "" && line == inBlock:
			inBlock = ""
			continue
		case inBlock != "":
			continue
		}
		out = append(out, line)
	}
	if inBlock != "" {
		return "", fmt.Errorf("unterminated managed block in %s (missing %q)", hostsFilePath, inBlock)
	}
	return strings.Join(out, "\n"), nil
}

func flushMacOSDNS() {
	_ = exec.Command("dscacheutil", "-flushcache").Run()
	_ = exec.Command("killall", "-HUP", "mDNSResponder").Run()
	fmt.Println("Flushed macOS DNS cache")
}

// realUserHome resolves the invoking user's home directory even under sudo.
func realUserHome() string {
	if su := strings.TrimSpace(os.Getenv("SUDO_USER")); su != "" && su != "root" {
		if u, err := user.Lookup(su); err == nil && u.HomeDir != "" {
			return u.HomeDir
		}
	}
	h, _ := os.UserHomeDir()
	return h
}

// chownDirForSudoUser restores ownership of certs created under `sudo` back to
// the invoking non-root user so subsequent non-root reads succeed.
func chownDirForSudoUser(dir string) {
	if os.Geteuid() != 0 {
		return
	}
	su := strings.TrimSpace(os.Getenv("SUDO_USER"))
	if su == "" || su == "root" {
		return
	}
	u, err := user.Lookup(su)
	if err != nil {
		return
	}
	uid, err1 := strconv.Atoi(u.Uid)
	gid, err2 := strconv.Atoi(u.Gid)
	if err1 != nil || err2 != nil {
		return
	}
	_ = filepath.Walk(dir, func(p string, _ os.FileInfo, err error) error {
		if err == nil {
			_ = os.Chown(p, uid, gid)
		}
		return nil
	})
	_ = os.Chown(filepath.Dir(dir), uid, gid)
}
