function gpmlEvalQuiet(wire, mode)
% One end-to-end GPML evaluation with output suppressed (the unit that is timed); mode 'gradient' for the gradient.
if nargin < 2
  evalc('gpmlReference(wire);');
else
  evalc('gpmlReference(wire, mode);');
end
end
