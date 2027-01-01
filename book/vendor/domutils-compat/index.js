// Restore the domutils v3 helpers removed in v4 while consumers migrate.
export * from "domutils-upstream";
export {
  hasChildren,
  isCDATA,
  isComment,
  isDocument,
  isTag,
  isText,
} from "domhandler";

/** @deprecated Use Array.prototype.find directly. */
export function findOneChild(test, nodes) {
  return nodes.find(test);
}
