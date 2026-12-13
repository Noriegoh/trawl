//go:build windows

package setup

import (
	"fmt"
	"strings"
	"unsafe"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

// AddToPath appends directory to the user PATH in the registry and notifies
// running applications of the change. The binary is installed per-user, so a
// machine-wide PATH entry would not match it.
func AddToPath(directory string) (string, error) {
	key, err := registry.OpenKey(
		registry.CURRENT_USER, `Environment`, registry.QUERY_VALUE|registry.SET_VALUE,
	)
	if err != nil {
		return "", fmt.Errorf("open user PATH: %w", err)
	}
	defer key.Close()

	current, valueType, err := key.GetStringValue("Path")
	if err != nil && err != registry.ErrNotExist {
		return "", err
	}
	if pathContains(current, directory) {
		return directory + " is already on the user PATH", nil
	}
	updated := current
	if updated != "" && !strings.HasSuffix(updated, ";") {
		updated += ";"
	}
	updated += directory
	if err := setPathValue(key, updated, valueType); err != nil {
		return "", err
	}
	broadcastEnvironmentChange()
	return "added " + directory + " to the user PATH", nil
}

func setPathValue(key registry.Key, value string, valueType uint32) error {
	if valueType == registry.EXPAND_SZ {
		return key.SetExpandStringValue("Path", value)
	}
	return key.SetStringValue("Path", value)
}

func pathContains(path, directory string) bool {
	for _, entry := range strings.Split(path, ";") {
		if strings.EqualFold(strings.TrimSpace(entry), directory) {
			return true
		}
	}
	return false
}

func broadcastEnvironmentChange() {
	const (
		hwndBroadcast   = 0xffff
		wmSettingChange = 0x001A
		smtoAbortIfHung = 0x0002
	)
	user32 := windows.NewLazySystemDLL("user32.dll")
	sendMessageTimeout := user32.NewProc("SendMessageTimeoutW")
	environment, _ := windows.UTF16PtrFromString("Environment")
	_, _, _ = sendMessageTimeout.Call(
		hwndBroadcast, wmSettingChange, 0,
		uintptr(unsafe.Pointer(environment)), smtoAbortIfHung, 5000, 0,
	)
}
