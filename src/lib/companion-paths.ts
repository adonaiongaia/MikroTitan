/** Downloads live in `<models>/<publisher>/<repo>/<file>`. */
export function isPathInRepoFolder(
  localPath: string,
  repo: string,
  remotePath: string,
): boolean {
  const folder = repo.replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
  const relative = remotePath.replace(/\\/g, "/").replace(/^\/+/, "");
  if (!folder || !relative) return false;
  const normalized = localPath.replace(/\\/g, "/");
  const suffix = `/${folder}/${relative}`;
  return normalized.endsWith(suffix) || normalized === suffix.slice(1);
}
