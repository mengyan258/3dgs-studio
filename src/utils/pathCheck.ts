export function validateColmapPath(path: string, allowSpaces = true): string | null {
  const trimmed = path.trim();
  if (!trimmed) return "路径不能为空";
  // eslint-disable-next-line no-control-regex
  if (!/^[\x00-\x7F]+$/.test(trimmed)) {
    return "路径包含中文或非 ASCII 字符，COLMAP 将无法兼容";
  }
  if (!allowSpaces && trimmed.includes(" ")) {
    return "不能包含空格";
  }
  return null;
}
