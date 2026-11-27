export function validateColmapPath(path: string): string | null {
  const trimmed = path.trim();
  if (!trimmed) return "路径不能为空";
  // eslint-disable-next-line no-control-regex
  if (!/^[\x00-\x7F]+$/.test(trimmed)) {
    return "路径包含中文或非 ASCII 字符，COLMAP 将无法兼容";
  }
  if (trimmed.includes(" ")) {
    return "路径包含空格，COLMAP 可能报错，请使用无空格路径";
  }
  return null;
}
