function gpscuderiaGradientQuiet(doc)
% One end-to-end GPmat gradient (build model from the wire document, differentiate) with output suppressed: the unit that is timed.
evalc('m = gpscuderiaToModel(doc); g = gpscuderiaGradient(m, doc);');
end
