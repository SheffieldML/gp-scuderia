function Xn = gpscuderiaQueryXnew(doc)
% Prefer x-query.Xnew, fall back to legacy x-reference.Xnew (CIP-000E).
% Octave's jsondecode may spell the hyphen as '_' or as '0x2D'.
q = extBlock(doc, 'query');
if isfield(q, 'Xnew')
  Xn = q.Xnew;
  return
end
ref = extBlock(doc, 'reference');
if ~isfield(ref, 'Xnew')
  error('gpscuderia:missing', 'no Xnew in x-query or x-reference');
end
Xn = ref.Xnew;


function s = extBlock(doc, name)
key = ['x_' name];
if isfield(doc, key), s = doc.(key); return; end
key = ['x0x2D' name];
if isfield(doc, key), s = doc.(key); return; end
s = struct();
